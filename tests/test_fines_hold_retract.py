from __future__ import annotations

import unittest
from unittest import mock

from glycryst_align.batch_vault.contracts import VaultLockConflict
from glycryst_align.mother_intake.contracts import KettleSnapshot, TimeBounds
from glycryst_align.pipeline import CrystallizerCoordinator

BOUNDS = TimeBounds(1000, 5000)


def majority_burst_snaps(prefix: str, n_burst: int = 2) -> list[KettleSnapshot]:
    """Two severe-burst lots plus one healthy lot -> uniformity_safe is False."""
    snaps = [
        KettleSnapshot(
            f"{prefix}-B{i}", f"K{i + 1}", 1200 + i, 1.36, 215.0, 2.10,
            (0.56, 0.20, 0.13, 0.07, 0.04), 79.0, campaign_lot=f"{prefix}-burst-{i}",
        )
        for i in range(n_burst)
    ]
    snaps.append(
        KettleSnapshot(
            f"{prefix}-OK", "K9", 1300, 1.35, 200.0, 2.60,
            (0.10, 0.22, 0.40, 0.21, 0.07), 150.0, campaign_lot=f"{prefix}-ok",
        )
    )
    return snaps


def drift_snaps() -> list[KettleSnapshot]:
    """One moderately drifting lot (downweighted) among healthy lots."""
    return [
        KettleSnapshot("D-1", "K1", 1200, 1.26, 185.0, 2.40, (0.35, 0.25, 0.24, 0.11, 0.05), 148.0, campaign_lot="camp-drift"),
        KettleSnapshot("O-1", "K2", 1201, 1.24, 180.0, 2.45, (0.10, 0.22, 0.40, 0.21, 0.07), 165.0, campaign_lot="camp-ok"),
        KettleSnapshot("O-2", "K3", 1202, 1.25, 182.0, 2.46, (0.11, 0.22, 0.40, 0.20, 0.07), 164.0, campaign_lot="camp-ok"),
    ]


class TestUniformityHoldAndRetract(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = CrystallizerCoordinator(vault_uri=":memory:")

    def tearDown(self) -> None:
        self.coord.dispose()

    def test_majority_burst_holds_previous_params_with_reason(self) -> None:
        base = self.coord.vault.latest_ckpt("cryst-p1")
        reply = self.coord.fold_and_seal("dk-hold", majority_burst_snaps("H"), BOUNDS, stride=2)

        self.assertFalse(reply["fines_arbiter"]["uniformity_safe"])
        self.assertTrue(reply["params_held"])
        self.assertEqual(reply["update"]["new_params"], list(base.params))
        self.assertEqual(reply["update"]["new_intercept"], base.intercept)
        reason = reply["hold_reason"]
        self.assertEqual(reason["code"], "UNIFORMITY_SAFE_CHECK_FAILED")
        self.assertEqual(reason["quarantined_lots"], ["H-burst-0", "H-burst-1"])
        self.assertLess(reason["healthy_lot_share"], reason["uniformity_safe_min"])

        tip = self.coord.vault.latest_ckpt("cryst-p1")
        self.assertEqual(tip.params, base.params)
        self.assertEqual(tip.intercept, base.intercept)
        # Isolation records of the burst lots are persisted for the sealed fold.
        lots = {q.campaign_lot for q in self.coord.vault.read_quarantine()}
        self.assertEqual(lots, {"H-burst-0", "H-burst-1"})

        # Idempotent replay still serves the cached held reply.
        replay = self.coord.fold_and_seal("dk-hold", majority_burst_snaps("H"), BOUNDS, stride=2)
        self.assertTrue(replay["dedup_hit"])
        self.assertTrue(replay["params_held"])
        self.assertEqual(replay["ckpt_key"], reply["ckpt_key"])

    def test_uniform_batch_still_updates_params(self) -> None:
        snaps = [
            KettleSnapshot("U-1", "K1", 1200, 1.30, 190.0, 2.50, (0.10, 0.22, 0.40, 0.21, 0.07), 158.0, campaign_lot="camp-u1"),
            KettleSnapshot("U-2", "K2", 1201, 1.26, 185.0, 2.47, (0.11, 0.22, 0.40, 0.20, 0.07), 160.0, campaign_lot="camp-u2"),
        ]
        reply = self.coord.fold_and_seal("dk-u", snaps, BOUNDS, stride=2)
        self.assertFalse(reply["params_held"])
        self.assertNotIn("hold_reason", reply)
        self.assertNotEqual(reply["update"]["new_params"], reply["update"]["old_params"])

    def test_conflict_leaves_no_quarantine_residue(self) -> None:
        with mock.patch.object(
            self.coord.vault, "seal_checkpoint", side_effect=VaultLockConflict("simulated CAS conflict")
        ):
            with self.assertRaises(VaultLockConflict):
                self.coord.fold_and_seal("dk-cf", majority_burst_snaps("C"), BOUNDS, stride=2)
        self.assertEqual(self.coord.vault.read_quarantine(), [])

    def test_retract_clears_quarantine_and_resubmit_matches_no_fault(self) -> None:
        snaps = drift_snaps()
        first = self.coord.fold_and_seal("dk-drift", snaps, BOUNDS, stride=2)
        self.assertIn("camp-drift", first["fines_arbiter"]["downweighted_lots"])
        self.assertEqual(len(self.coord.vault.read_quarantine()), 1)

        out = self.coord.retract_campaign("camp-drift", note="late_drift")
        self.assertEqual(out["cleared_quarantine"], 1)
        self.assertEqual(self.coord.vault.read_quarantine(), [])

        second = self.coord.fold_and_seal("dk-drift", snaps, BOUNDS, stride=2)
        self.assertFalse(second["dedup_hit"])
        self.assertEqual(second["ckpt_key"], first["ckpt_key"])
        self.assertEqual(second["update"], first["update"])
        self.assertEqual(second["psd_metrics"], first["psd_metrics"])

    def test_quarantined_zero_weight_lot_is_retractable(self) -> None:
        first = self.coord.fold_and_seal("dk-q", majority_burst_snaps("Q"), BOUNDS, stride=2)
        self.assertTrue(first["params_held"])

        out = self.coord.retract_campaign("Q-burst-0", note="late_burst")
        self.assertEqual(out["retracted_keys"], [first["ckpt_key"]])
        self.assertEqual(out["cleared_quarantine"], 2)
        self.assertEqual(self.coord.vault.read_quarantine(), [])

        second = self.coord.fold_and_seal("dk-q", majority_burst_snaps("Q"), BOUNDS, stride=2)
        self.assertEqual(second["ckpt_key"], first["ckpt_key"])
        self.assertEqual(second["update"], first["update"])
        self.assertTrue(second["params_held"])

    def test_api_retract_then_quarantine_list_is_empty(self) -> None:
        from glycryst_align.http_api import GlyCrystApi

        api = GlyCrystApi(self.coord)
        snaps = drift_snaps()
        payload = {
            "dedup_key": "dk-api",
            "window_floor_ts": BOUNDS.window_floor_ts,
            "window_ceil_ts": BOUNDS.window_ceil_ts,
            "snapshots": [s.to_mapping() for s in snaps],
            "stride": 2,
        }
        import json

        st, _ = api.dispatch("POST", "/cryst/v1/kettles/fold", json.dumps(payload).encode("utf-8"))
        self.assertEqual(st, 200)
        st, body = api.dispatch("GET", "/cryst/v1/quarantine")
        self.assertEqual(st, 200)
        self.assertEqual(body["count"], 1)

        st, body = api.dispatch(
            "POST", "/cryst/v1/kettles/retract", json.dumps({"campaign_lot": "camp-drift", "note": "t"}).encode("utf-8")
        )
        self.assertEqual(st, 200)
        self.assertEqual(body["cleared_quarantine"], 1)
        st, body = api.dispatch("GET", "/cryst/v1/quarantine")
        self.assertEqual(st, 200)
        self.assertEqual(body["count"], 0)

        # Resubmission through the API succeeds with the original checkpoint key.
        st, body = api.dispatch("POST", "/cryst/v1/kettles/fold", json.dumps(payload).encode("utf-8"))
        self.assertEqual(st, 200)
        self.assertFalse(body["dedup_hit"])


if __name__ == "__main__":
    unittest.main()
