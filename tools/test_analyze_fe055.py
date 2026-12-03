"""Model-free FE055 trace/occupancy regressions (normal and -O)."""
import tempfile
import unittest
from pathlib import Path
from analyze_fe055 import parse_trace, summarize, quant_stats, TraceError


def route(layer, pos, kind="serial"):
    ids = " ".join(f"{e}:{2 if e < 4 else 4}:{100 if e < 4 else 200}" for e in range(8))
    return f"FE055 ROUTE {kind} {layer} {pos} 8 {ids}"


def serial(n=9):
    return [route(layer,pos) for pos in range(n) for layer in range(40)]


def grouped():
    records = []
    for layer in range(40):
        records.append(f"FE055 GROUP {layer} 0 128 8 4 2 2 200 200 "
                       "0:m 1:m 2:r 3:r 4:h 5:h 6:h 7:h")
        records.extend(route(layer,pos,"grouped") for pos in range(128))
        records.append(f"FE055 PHASE {layer} 0 30 1 2 9 1 10 4")
    records.extend(route(layer,128) for layer in range(40))
    return records


class TraceTests(unittest.TestCase):
    def load(self, events, footer=None):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"private.trace"
            p.write_text("\n".join(["FE055 BEGIN 1 40 256 8", *events,
                                   footer if footer is not None else f"FE055 END {len(events)} 0 0"])+"\n")
            return parse_trace(p)

    def test_serial_reuse_exact(self):
        report = summarize(self.load(serial()),1)
        n4 = report["window_metrics"]["decode_forward:serial"]["4"]
        self.assertEqual(n4["windows"],80)
        self.assertEqual(n4["per_quant"]["2"]["occupancy_histogram"],{"4":320})
        self.assertEqual(n4["per_quant"]["2"]["logical_routed_bytes"],128000)
        self.assertEqual(n4["per_quant"]["2"]["logical_unique_bytes"],32000)
        self.assertEqual(n4["per_quant"]["2"]["logical_reuse_fraction"],.75)

    def test_distinct_experts_have_no_reuse(self):
        result=quant_stats([[{1:(2,100)},{2:(2,100)}]])
        self.assertEqual(result["per_quant"]["2"]["logical_reuse_fraction"],0)
        self.assertIsNone(result["per_quant"]["4"]["logical_reuse_fraction"])

    def test_complete_grouped_layer_records(self):
        report=summarize(self.load(grouped()),129)
        stage=report["grouped_stage"]
        self.assertEqual(stage["groups"],40)
        self.assertEqual(stage["hits"],160)
        self.assertEqual(stage["mapped_bytes"],8000)
        self.assertEqual(stage["pread_bytes"],8000)
        self.assertEqual(stage["unique_packed_bytes_by_quant_and_source"]["4"]["h"],32000)
        self.assertEqual(stage["phase_wall_sums_ms"]["shared_inclusive_wall_ms"],400)
        self.assertEqual(report["window_metrics"]["prefill:grouped"]["128"]["windows"],40)
        self.assertEqual(report["window_metrics"]["prefill:serial"]["1"]["windows"],40)

    def test_truncated_refused(self):
        for footer in ("", "FE055 END 360 1 0", "FE055 END 360 0 1",
                       "FE055 END 359 0 0"):
            with self.subTest(footer=footer), self.assertRaises(TraceError):
                self.load(serial(),footer)

    def test_duplicate_route_refused(self):
        with self.assertRaisesRegex(TraceError,"duplicate route"):
            self.load(serial()+[route(0,0)])

    def test_missing_layer_refused(self):
        with self.assertRaisesRegex(TraceError,"layer coverage"):
            self.load(serial()[:-1])

    def test_missing_position_refused(self):
        with self.assertRaisesRegex(TraceError,"missing logical positions"):
            self.load([route(l,p) for p in (0,2) for l in range(40)])

    def test_inconsistent_expert_size_refused(self):
        records=serial()
        records[40]=records[40].replace("0:2:100","0:2:101")
        with self.assertRaisesRegex(TraceError,"identity changed"):
            self.load(records)

    def test_duplicate_expert_refused(self):
        records=serial()
        records[0]=records[0].replace("1:2:100","0:2:100")
        with self.assertRaisesRegex(TraceError,"invalid expert"):
            self.load(records)

    def test_stage_size_refused(self):
        records=grouped()
        records[0]=records[0].replace("2 2 200 200","2 2 201 200")
        with self.assertRaisesRegex(TraceError,"staging bytes"):
            self.load(records)

    def test_missing_group_phase_refused(self):
        records=grouped()
        records.remove("FE055 PHASE 0 0 30 1 2 9 1 10 4")
        with self.assertRaisesRegex(TraceError,"GROUP/PHASE mismatch"):
            self.load(records)

    def test_nan_phase_refused(self):
        records=grouped()
        records[129]="FE055 PHASE 0 0 NaN 1 2 9 1 10 4"
        with self.assertRaisesRegex(TraceError,"invalid phase"):
            self.load(records)

    def test_mixed_execution_kind_refused(self):
        records=serial()
        records[0]=route(0,0,"grouped")
        with self.assertRaisesRegex(TraceError,"mixed execution kinds"):
            self.load(records)

    def test_missing_group_source_refused(self):
        records=grouped()
        records[0]=records[0].replace(" 7:h","")
        with self.assertRaisesRegex(TraceError,"missing group source"):
            self.load(records)

    def test_phase_boundary_refused(self):
        with self.assertRaisesRegex(TraceError,"crosses declared"):
            summarize(self.load(grouped()),127)


if __name__ == "__main__":
    unittest.main()
