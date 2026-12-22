import random
import time
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ToolCallTrace:
    tool_name: str
    latency_ms: float
    valid_schema: bool
    status: str  # "ok" or "error"
    error_type: Optional[str] = None


@dataclass
class AgentRunTrace:
    run_id: int
    http_status: int  # Always 200 to simulate silent failures
    total_latency_ms: float
    steps: int
    tool_calls: List[ToolCallTrace] = field(default_factory=list)
    injected_fault: Optional[str] = None


class MockAgent:
    """Simulates a 3-tool AI agent with configurable silent-failure injection."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def _call_tool(
        self, tool_name: str, latency_ms: float, valid_schema: bool = True, error_type: Optional[str] = None
    ) -> ToolCallTrace:
        # Simulate lightweight non-blocking delay scaled down for fast benchmarking
        time.sleep(0.001)
        return ToolCallTrace(
            tool_name=tool_name,
            latency_ms=round(latency_ms, 2),
            valid_schema=valid_schema,
            status="ok" if (valid_schema and not error_type) else "error",
            error_type=error_type,
        )

    def run(self, run_id: int, fault: Optional[str] = None) -> AgentRunTrace:
        """
        fault options:
          - None: healthy run (2 steps, ~250ms total)
          - "latency_spike": tool stalls to ~1800ms
          - "schema_drift": passes malformed JSON/args, agent recovers silently
          - "retry_storm": loops 6 times on a flaky API before giving up
        """
        calls: List[ToolCallTrace] = []

        if fault == "latency_spike":
            calls.append(self._call_tool("search", latency_ms=self.rng.uniform(90, 140)))
            calls.append(self._call_tool("get_order", latency_ms=self.rng.uniform(1600, 2200)))
        elif fault == "schema_drift":
            calls.append(self._call_tool("search", latency_ms=self.rng.uniform(90, 140)))
            calls.append(
                self._call_tool(
                    "get_order",
                    latency_ms=self.rng.uniform(120, 180),
                    valid_schema=False,
                    error_type="malformed_args",
                )
            )
            calls.append(self._call_tool("send_email", latency_ms=self.rng.uniform(100, 150)))
        elif fault == "retry_storm":
            for attempt in range(6):
                calls.append(
                    self._call_tool(
                        "get_order",
                        latency_ms=self.rng.uniform(220, 340),
                        valid_schema=True,
                        error_type="timeout_retry" if attempt < 5 else None,
                    )
                )
        else:
            # Healthy baseline: 2 tool calls
            calls.append(self._call_tool("search", latency_ms=self.rng.uniform(80, 150)))
            calls.append(self._call_tool("get_order", latency_ms=self.rng.uniform(100, 180)))

        total_latency = round(sum(c.latency_ms for c in calls), 2)
        return AgentRunTrace(
            run_id=run_id,
            http_status=200,  # Silent failure: HTTP layer looks green
            total_latency_ms=total_latency,
            steps=len(calls),
            tool_calls=calls,
            injected_fault=fault,
        )