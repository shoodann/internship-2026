"""Expose worker-local cleanup as a named RPC so vLLM never serializes a Python callable."""


class CleanupExtension:
    def latentmas_cleanup_distributed(self):
        from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
        self.shutdown()
        cleanup_dist_env_and_memory()
