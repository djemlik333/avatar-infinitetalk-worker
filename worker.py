import os
from vastai import BenchmarkConfig, HandlerConfig, LogActionConfig, Worker, WorkerConfig

worker_config = WorkerConfig(
    model_server_url="http://127.0.0.1",
    model_server_port=int(os.environ.get("MODEL_SERVER_PORT", "8000")),
    model_log_file=os.environ.get("MODEL_LOG_FILE", "/workspace/logs/model_server.log"),
    handlers=[
        HandlerConfig(
            route="/v1/render",
            allow_parallel_requests=False,
            max_queue_time=600.0,
            workload_calculator=lambda payload: float(
                (payload.get("payload", payload).get("duration_sec") or 8.0) * 15.0
            ),
        ),
        HandlerConfig(
            route="/health",
            allow_parallel_requests=True,
            workload_calculator=lambda _payload: 0.0,
        ),
    ],
    log_action_config=LogActionConfig(
        on_load=["AVATAR_WORKER_READY"],
        on_error=["FATAL_WORKER_ERROR"],
    ),
    benchmark_config=BenchmarkConfig(
        target_route="/health",
        benchmark_payload={},
        runs=1,
    ),
)

if __name__ == "__main__":
    Worker(worker_config).run()
