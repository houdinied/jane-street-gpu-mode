"""
Client framework for GPU inference game.
Provides base class for participants to implement.
"""

import socket
import threading
import time
import queue
from collections import defaultdict
from typing import Dict, List, Optional, Callable, Any, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod

from protocol import (
    ProtocolHandler,
    SocketReader,
    SocketWriter,
    RegisterMessage,
    InferenceRequest,
    InferenceResponse,
    ScoreUpdate,
    Heartbeat,
    ErrorMessage,
)


@dataclass
class PendingRequest:
    """A pending inference request."""

    unique_id: int
    symbol: str
    features: List[float]
    received_time: float

    def age_ms(self) -> float:
        """Get age of request in milliseconds."""
        return (time.time() - self.received_time) * 1000


class BaseInferenceClient(ABC):
    """
    Base class for inference clients.
    Participants should inherit from this and implement process_batch().
    """

    def __init__(
        self,
        num_symbols: int,
        server_host: str = "localhost",
        server_port: int = 8080,
        max_queue_size: int = 100,
        batch_size_target: int = 4,
        batch_timeout_ms: float = 1000.0,
        min_batch_wait_ms: float = 1.0,
    ):
        """
        Initialize the client.

        Args:
            server_host: Server hostname
            server_port: Server TCP port
            max_queue_size: Maximum pending requests per symbol
            batch_size_target: Target batch size for processing
            batch_timeout_ms: Maximum time to wait for batch completion
            min_batch_wait_ms: Minimum time to wait before processing any batch
        """

        self.num_symbols = num_symbols
        self.server_host = server_host
        self.server_port = server_port
        self.max_queue_size = max_queue_size
        
        # Batching parameters
        self.batch_size_target = batch_size_target
        self.batch_timeout_ms = batch_timeout_ms
        self.min_batch_wait_ms = min_batch_wait_ms

        # Connection
        self.socket = None
        self.reader = None
        self.writer = None

        # Request queues by symbol
        self.request_queues: Dict[str, queue.Queue] = defaultdict(
            lambda: queue.Queue(maxsize=max_queue_size)
        )
        self.queue_lock = threading.RLock()

        # Threading
        self.running = False
        self.receive_thread = None
        self.process_thread = None

        # Response tracking
        self.response_queue = queue.Queue()

        # Map request id -> symbol for scoring attribution
        self._id_to_symbol: Dict[int, str] = {}

        # Per-symbol rolling metrics (EMA) updated from ScoreUpdate
        # Keys: symbol -> {
        #   'count': int,
        #   'ema_pnl': float,
        #   'ema_acc': float,
        #   'ema_latency_ms': float,
        #   'last_update': float,
        # }
        self.symbol_stats: Dict[str, Dict[str, float]] = defaultdict(dict)
        self._ema_alpha = 0.05  # smoothing factor for EMAs
        self._last_stats_log = 0.0
        
        # Batching state
        self.accumulated_requests: Dict[str, List[PendingRequest]] = defaultdict(list)
        self.first_request_time: Optional[float] = None
        self.batch_stats = {'total_batches': 0, 'total_requests': 0}

    @abstractmethod
    def process_batch(
        self, requests_by_symbol: Dict[str, List[PendingRequest]]
    ) -> InferenceResponse:
        pass

    def connect(self) -> bool:
        """Connect to the server."""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect((self.server_host, self.server_port))

            self.reader = SocketReader(self.socket)
            self.writer = SocketWriter(self.socket)

            # Send registration
            reg_msg = RegisterMessage()
            if not self.writer.send_message(reg_msg):
                print(f"Failed to send registration")
                return False

            print(f"Connected to {self.server_host}:{self.server_port}")
            return True

        except Exception as e:
            print(f"Connection failed: {e}")
            return False

    def disconnect(self):
        """Disconnect from server."""
        if self.socket:
            try:
                self.socket.close()
            except:
                pass
            self.socket = None

    def _receive_loop(self):
        """Background thread to receive messages from server."""

        last_heartbeat_send = 0
        assert self.reader
        assert self.writer

        while self.running:
            try:
                messages = self.reader.read_all_available()

                for msg in messages:
                    if isinstance(msg, InferenceRequest):
                        self._handle_request(msg)
                    elif isinstance(msg, ScoreUpdate):
                        self._handle_score(msg)
                    elif isinstance(msg, ErrorMessage):
                        print(f"Server error: {msg.error}")

                time_seconds = int(time.time())
                if time_seconds % 5 == 0 and (time_seconds - last_heartbeat_send) >= 5:
                    self.writer.send_message(Heartbeat(timestamp=time.time()))
                    last_heartbeat_send = time_seconds

                time.sleep(0.001)

            except Exception as e:
                if self.running:
                    print(f"Receive error: {e}")
                    break

    def _handle_request(self, request: InferenceRequest):
        """Handle incoming inference request."""

        for unique_id, symbol, features in zip(
            request.unique_ids, request.symbols, request.features
        ):
            pending = PendingRequest(
                unique_id=unique_id,
                symbol=symbol,
                features=features,
                received_time=time.time(),
            )

            with self.queue_lock:
                try:
                    self.request_queues[symbol].put_nowait(pending)
                    # Track id -> symbol for later score attribution
                    self._id_to_symbol[unique_id] = symbol
                except queue.Full:
                    print(f"Queue full for symbol {symbol}, dropping request")

    def _handle_score(self, score: ScoreUpdate):
        """Handle score update from server."""
        now = time.time()
        alpha = self._ema_alpha
        for uid, pnl, acc, lat in zip(
            score.unique_ids, score.trade_pnls, score.accuracies, score.latencies_ms
        ):
            symbol = self._id_to_symbol.pop(uid, None)
            if symbol is None:
                # Could be late or missing; skip attribution
                continue

            stats = self.symbol_stats.setdefault(
                symbol,
                {
                    "count": 0.0,
                    "ema_pnl": 0.0,
                    "ema_acc": 0.0,
                    "ema_latency_ms": 0.0,
                    "last_update": now,
                },
            )

            # Increment count
            stats["count"] = stats.get("count", 0.0) + 1.0

            # Initialize EMAs on first update with the first observation
            if stats["count"] <= 1.0:
                stats["ema_pnl"] = float(pnl)
                stats["ema_acc"] = float(acc)
                stats["ema_latency_ms"] = float(lat)
            else:
                stats["ema_pnl"] = (1 - alpha) * stats["ema_pnl"] + alpha * float(pnl)
                stats["ema_acc"] = (1 - alpha) * stats["ema_acc"] + alpha * float(acc)
                stats["ema_latency_ms"] = (1 - alpha) * stats["ema_latency_ms"] + alpha * float(lat)

            stats["last_update"] = now

        # Periodically print quick top-5 by EMA PnL for visibility
        if int(now) % 5 == 0 and (int(now) != int(self._last_stats_log)):
            self._last_stats_log = now
            top = self.get_symbol_rankings(criterion="ema_pnl", top_k=5)
            if top:
                summary = ", ".join(
                    f"{sym}:{pnl:+.4f}|acc:{acc:.3f}|lat:{lat:.0f}ms|n:{int(cnt)}"
                    for sym, (pnl, acc, lat, cnt) in top
                )
                #print(f"Top symbols (EMA PnL): {summary}")

    def get_symbol_rankings(
        self, criterion: str = "ema_pnl", top_k: int = 10, min_count: int = 5
    ) -> List[Tuple[str, Tuple[float, float, float, float]]]:
        """Return top-K symbols by chosen criterion with basic support stats.

        Returns: list of (symbol, (criterion_value, ema_acc, ema_latency_ms, count))
        """
        valid = []
        for sym, s in self.symbol_stats.items():
            cnt = float(s.get("count", 0.0))
            if cnt < min_count:
                continue
            val = float(s.get(criterion, float("nan")))
            acc = float(s.get("ema_acc", 0.0))
            lat = float(s.get("ema_latency_ms", 0.0))
            valid.append((sym, (val, acc, lat, cnt)))

        reverse = True  # higher is better by default (PnL/accuracy)
        if criterion in {"ema_latency_ms"}:
            reverse = False
        valid.sort(key=lambda x: x[1][0], reverse=reverse)
        return valid[:top_k]

    def _process_loop(self):
        """Background thread to process inference requests with dynamic batching."""
        while self.running:
            try:
                # Get new requests and add to accumulator
                new_requests = self._gather_requests()
                current_time = time.time()
                
                # Add new requests to accumulator
                if new_requests:
                    for symbol, reqs in new_requests.items():
                        self.accumulated_requests[symbol].extend(reqs)
                    
                    # Track timing of first request in batch
                    if self.first_request_time is None:
                        self.first_request_time = current_time
                
                # Check if we should process accumulated batch
                total_accumulated = sum(len(reqs) for reqs in self.accumulated_requests.values())
                
                if total_accumulated > 0:
                    wait_time_ms = (current_time - (self.first_request_time or current_time)) * 1000
                    
                    # Process batch if conditions are met
                    should_process = (
                        total_accumulated >= self.batch_size_target or  # Size threshold
                        wait_time_ms >= self.batch_timeout_ms or        # Timeout threshold
                        (total_accumulated > 0 and wait_time_ms >= self.min_batch_wait_ms)  # Minimum wait
                    )
                    
                    if should_process:
                        # Process the accumulated batch
                        batch_to_process = dict(self.accumulated_requests)
                        
                        # Call user's implementation
                        batch_start = time.time()
                        response = self.process_batch(batch_to_process)
                        batch_time_ms = (time.time() - batch_start) * 1000
                        
                        if self.writer and not self.writer.send_message(response):
                            print(f"Failed to send response for {response.unique_ids = }")
                        
                        # Update batch statistics
                        self.batch_stats['total_batches'] += 1
                        self.batch_stats['total_requests'] += total_accumulated
                        
                        # Log batch info periodically
                        if self.batch_stats['total_batches'] % 100 == 0:
                            avg_batch_size = self.batch_stats['total_requests'] / self.batch_stats['total_batches']
                            #print(f"Batch stats: {self.batch_stats['total_batches']} batches, "
                                  f"avg size: {avg_batch_size:.1f}, last batch: {total_accumulated} reqs, "
                                  f"wait: {wait_time_ms:.1f}ms, process: {batch_time_ms:.1f}ms")
                        
                        # Reset accumulator
                        self.accumulated_requests.clear()
                        self.first_request_time = None
                
                # Short sleep if no processing occurred
                if total_accumulated == 0:
                    time.sleep(0.001)

            except Exception as e:
                print(f"Process error: {e}")
                import traceback

                traceback.print_exc()
                time.sleep(0.1)

    def _gather_requests(self) -> Dict[str, List[PendingRequest]]:
        """Gather all pending requests by symbol."""
        requests_by_symbol = {}

        with self.queue_lock:
            for symbol, q in self.request_queues.items():
                requests = []

                while not q.empty():
                    try:
                        req = q.get_nowait()
                        requests.append(req)
                    except queue.Empty:
                        break

                if len(requests) > 0:
                    requests_by_symbol[symbol] = requests

        return requests_by_symbol

    def run(self):
        """Main client run loop."""
        if not self.connect():
            return

        self.running = True

        # Start background threads
        self.receive_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self.receive_thread.start()

        self.process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.process_thread.start()

        print(f"Client running. Press Ctrl+C to stop.")

        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            self.stop()

    def stop(self):
        """Stop the client."""
        self.running = False

        # Wait for threads
        if self.receive_thread:
            self.receive_thread.join(timeout=1)
        if self.process_thread:
            self.process_thread.join(timeout=1)

        self.disconnect()
