import unittest

try:
    import torch
    from tensordict import TensorDict

    from verl.protocol import DataProto

    DATAPROTO_DEPS_ERROR = None
except ModuleNotFoundError as exc:
    torch = None
    TensorDict = None
    DataProto = None
    DATAPROTO_DEPS_ERROR = exc


def make_batch(step: int) -> DataProto:
    batch = TensorDict(
        {
            "input_ids": torch.full((2, 8), step, dtype=torch.int64),
            "attention_mask": torch.ones(2, 8, dtype=torch.int64),
            "position_ids": torch.arange(8, dtype=torch.int64).repeat(2, 1),
            "prompts": torch.zeros(2, 4, dtype=torch.int64),
            "responses": torch.zeros(2, 4, dtype=torch.int64),
            "response_mask": torch.ones(2, 4, dtype=torch.int64),
            "rollout_log_probs": torch.zeros(2, 4, dtype=torch.float32),
        },
        batch_size=(2,),
    )
    return DataProto(
        batch=batch,
        meta_info={
            "staleness_tau": 2,
            "rollout_producer_step": step,
            "rollout_version": step,
            "behavior_logprob_key": "rollout_log_probs",
            "response_mask_key": "response_mask",
        },
    )


class TestE000StaleQueue(unittest.TestCase):
    @unittest.skipIf(DATAPROTO_DEPS_ERROR is not None, f"missing DataProto dependency: {DATAPROTO_DEPS_ERROR}")
    def test_token_dtypes_round_trip_without_touching_logprobs(self):
        dp = make_batch(step=1)

        dp = DataProto.convert_keys_to_int32(dp)
        for key in ["input_ids", "attention_mask", "position_ids", "prompts", "responses", "response_mask"]:
            self.assertEqual(dp.batch[key].dtype, torch.int32)
        self.assertEqual(dp.batch["rollout_log_probs"].dtype, torch.float32)

        dp = DataProto.convert_keys_to_int64(dp)
        for key in ["input_ids", "attention_mask", "position_ids", "prompts", "responses", "response_mask"]:
            self.assertEqual(dp.batch[key].dtype, torch.int64)
        self.assertEqual(dp.batch["rollout_log_probs"].dtype, torch.float32)

    @unittest.skipIf(DATAPROTO_DEPS_ERROR is not None, f"missing DataProto dependency: {DATAPROTO_DEPS_ERROR}")
    def test_fifo_pop_preserves_stale_metadata(self):
        queue = []
        tau = 2
        popped = None

        for step in range(3):
            queue.append(DataProto.convert_keys_to_int32(make_batch(step=step)))
            if len(queue) > tau:
                popped = DataProto.convert_keys_to_int64(queue.pop(0))

        self.assertIsNotNone(popped)
        self.assertEqual(len(queue), tau)
        self.assertEqual(popped.meta_info["rollout_producer_step"], 0)
        self.assertEqual(popped.meta_info["rollout_version"], 0)
        self.assertEqual(popped.meta_info["behavior_logprob_key"], "rollout_log_probs")
        self.assertEqual(popped.meta_info["response_mask_key"], "response_mask")
        self.assertEqual(popped.batch["input_ids"].dtype, torch.int64)


if __name__ == "__main__":
    unittest.main()
