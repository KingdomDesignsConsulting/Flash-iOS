"""Model-free arm-parser checks. Never starts a process or loads a model."""
import tempfile
from pathlib import Path
import struct
import unittest
from unittest.mock import patch
import subprocess
from run_fe055_observation import (parse_cli, prompt_count, parse_pipeline,
                                   parse_prefill_direct, no_production_listener)


LOG="""[debug] Top 5 logits (next_token=100):
[ttft] 200 ms (prefill 257 tokens + lm_head 5 ms)
[gen 1/3] token_id=101 (50 ms, 20.00 tok/s)
[gen 2/3] token_id=102 (51 ms, 19.61 tok/s)
Tokens:         3 generated
"""
PREFILL=("[prefill-nrow-profile-direct] full_layers=10 full_qkv=1.000ms "
         "full_rowwise=2.000ms full_grouped=3.000ms linear_layers=30 "
         "linear_batch=4.000ms linear_post_batch=5.000ms linear_rowwise=0.000ms "
         "linear_grouped=6.000ms linear_grouping=0.100ms linear_stage=0.200ms "
         "linear_expert=2.000ms linear_cache=0.100ms linear_shared=1.000ms "
         "linear_combine=0.400ms\n")
PIPELINE="""[pipeline-profile — FINAL CLOSED decode timeline]
  decode tokens:                  2
  [GPU serial timeline]
  CMD1 actual GPU:                1.000 ms/token
  CMD2 actual GPU:                2.000 ms/token
  CMD3 actual GPU:                3.000 ms/token
  LM head actual GPU:             4.000 ms/token
  GPU timestamp coverage:         80/80 CMD1+CMD2, 80/80 CMD3
  CMD2->CMD3 gap coverage:        80/80 layers
  [End-to-end token wall clock]
  measured token wall clock:       50.000 ms/token (20.00 tok/s)
  partition closure error:         0.000000 ms/token
"""


class ObservationParserTests(unittest.TestCase):
    def test_cli_counts_and_digest(self):
        a=parse_cli(LOG,257,3)
        self.assertEqual(a["decode_forward_steps"],2)
        self.assertEqual(a["decode_step_ms_rounded"],[50,51])
        self.assertEqual(a["ttft_ms_rounded"],200)
        self.assertEqual(len(a["generated_token_sha256"]),64)
        b=parse_cli(LOG.replace("token_id=102","token_id=103"),257,3)
        self.assertNotEqual(a["generated_token_sha256"],b["generated_token_sha256"])

    def test_invalid_cli_log(self):
        for text in (LOG.replace("257 tokens","256 tokens"),
                     LOG.replace("gen 2/3","gen 1/3"),
                     LOG.replace("Tokens:         3","Tokens:         2"),
                     LOG.replace("next_token=100","next_token=bad")):
            with self.subTest(text=text),self.assertRaises(RuntimeError):
                parse_cli(text,257,3)

    def test_prompt_file(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"fixture.bin"
            path.write_bytes(struct.pack("<I",129)+b"\0"*(4*129))
            self.assertEqual(prompt_count(path),129)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(RuntimeError):
                prompt_count(path)

    def test_prefill_timing(self):
        chunks=parse_prefill_direct(PREFILL+PREFILL)
        self.assertEqual(len(chunks),2)
        self.assertEqual(chunks[0]["full_layers"],10)
        self.assertEqual(chunks[1]["linear_combine"],.4)
        with self.assertRaises(RuntimeError):
            parse_prefill_direct(PREFILL.replace("full_layers=10","full_layers=9"))

    def test_pipeline_coverage(self):
        report=parse_pipeline(PIPELINE,2)
        self.assertTrue(report["complete_transformer_timestamp_coverage"])
        partial=parse_pipeline(PIPELINE.replace("80/80 CMD1","79/80 CMD1"),2)
        self.assertFalse(partial["complete_transformer_timestamp_coverage"])
        with self.assertRaises(RuntimeError):
            parse_pipeline(PIPELINE,3)
        with self.assertRaises(RuntimeError):
            parse_pipeline(PIPELINE.replace("80/80 CMD3","81/80 CMD3"),2)

    def test_listener_absence_requires_clean_negative(self):
        with patch("run_fe055_observation.subprocess.run",
                   return_value=subprocess.CompletedProcess([],1,"","")) as m:
            no_production_listener()
            self.assertIn("11241"," ".join(m.call_args.args[0]))
        for result in (subprocess.CompletedProcess([],0,"owner",""),
                       subprocess.CompletedProcess([],1,"","unexpected"),
                       subprocess.CompletedProcess([],2,"","")):
            with patch("run_fe055_observation.subprocess.run",return_value=result):
                with self.assertRaises(RuntimeError):
                    no_production_listener()


if __name__=="__main__":
    unittest.main()
