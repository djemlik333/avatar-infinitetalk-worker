import os
from vastai import BenchmarkConfig, HandlerConfig, LogActionConfig, Worker, WorkerConfig

worker_config = WorkerConfig(
    model_server_url="http://127.0.0.1",
    model_server_port=int(os.environ.get("MODEL_SERVER_PORT", "8000")),
    model_log_file=os.environ.get("MODEL_LOG_FILE", "/workspace/logs/model_server.log"),
    model_healthcheck_url="/health",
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
            benchmark_config=BenchmarkConfig(
                dataset=[{}],
                runs=1,
            ),
            workload_calculator=lambda _payload: 1.0,
        ),
    ],
    log_action_config=LogActionConfig(
        on_load=["AVATAR_WORKER_READY"],
        on_error=["FATAL_WORKER_ERROR"],
        on_info=["Downloading", "Installing", "Loading InfiniteTalk", "WEIGHTS READY"],
    ),
)

if __name__ == "__main__":
    Worker(worker_config).run()
