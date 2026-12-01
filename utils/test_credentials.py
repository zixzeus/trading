import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from utils.credentials import (
    get_ctpbee_connect_info,
    get_emquant_credentials,
    get_tqsdk_credentials,
    get_tushare_token,
    load_dotenv,
)


class CredentialsTest(unittest.TestCase):
    def test_simnow_groups_and_7x24(self):
        with patch.dict(os.environ, {"CTP_ENV": "simnow"}, clear=True), patch(
            "utils.credentials.load_dotenv"
        ):
            with self.assertRaises(RuntimeError):
                get_ctpbee_connect_info()

        env = {
            "CTP_ENV": "simnow",
            "CTP_SIM_BROKER_ID": "0000",
            "CTP_SIM_USERID": "sim_user",
            "CTP_SIM_PASSWORD": "sim_password",
            "CTP_SIM_TD_ADDRESS": "tcp://127.0.0.1:30001",
            "CTP_SIM_MD_ADDRESS": "tcp://127.0.0.1:30011",
            "CTP_SIM_TD_ADDRESS_2": "tcp://127.0.0.1:30002",
            "CTP_SIM_MD_ADDRESS_2": "tcp://127.0.0.1:30012",
            "CTP_SIM_TD_ADDRESS_3": "tcp://127.0.0.1:30003",
            "CTP_SIM_MD_ADDRESS_3": "tcp://127.0.0.1:30013",
            "CTP_SIM_7X24_TD_ADDRESS": "tcp://127.0.0.1:40001",
            "CTP_SIM_7X24_MD_ADDRESS": "tcp://127.0.0.1:40011",
            "CTP_SIM_APPID": "mock_sim_app",
            "CTP_SIM_AUTH_CODE": "mock_sim_auth",
            "CTP_SIM_PRODUCT_INFO": "mock_sim_prod",
        }
        with patch.dict(os.environ, env, clear=True), patch(
            "utils.credentials.load_dotenv"
        ):
            g1 = get_ctpbee_connect_info()
            self.assertEqual(g1["td_address"], "tcp://127.0.0.1:30001")
            self.assertEqual(g1["md_address"], "tcp://127.0.0.1:30011")

            g2 = get_ctpbee_connect_info(sim_group=2)
            self.assertEqual(g2["td_address"], "tcp://127.0.0.1:30002")

            g3 = get_ctpbee_connect_info(sim_group=3)
            self.assertEqual(g3["md_address"], "tcp://127.0.0.1:30013")

            s7x24 = get_ctpbee_connect_info("simnow_7x24")
            self.assertEqual(s7x24["td_address"], "tcp://127.0.0.1:40001")
            self.assertEqual(s7x24["md_address"], "tcp://127.0.0.1:40011")

    def test_live_requires_all_broker_fields(self):
        with patch.dict(
            os.environ,
            {
                "CTP_ENV": "live",
                "CTP_LIVE_USERID": "live_user",
                "CTP_LIVE_PASSWORD": "live_password",
            },
            clear=True,
        ), patch("utils.credentials.load_dotenv"):
            with self.assertRaises(RuntimeError):
                get_ctpbee_connect_info()

        live_env = {
            "CTP_ENV": "live",
            "CTP_LIVE_USERID": "live_user",
            "CTP_LIVE_PASSWORD": "live_password",
            "CTP_LIVE_BROKER_ID": "0001",
            "CTP_LIVE_MD_ADDRESS": "tcp://127.0.0.1:20001",
            "CTP_LIVE_TD_ADDRESS": "tcp://127.0.0.1:20002",
            "CTP_LIVE_APPID": "mock_live_app",
            "CTP_LIVE_AUTH_CODE": "mock_live_auth",
            "CTP_LIVE_PRODUCT_INFO": "mock_live_prod",
        }
        with patch.dict(os.environ, live_env, clear=True), patch(
            "utils.credentials.load_dotenv"
        ):
            cfg = get_ctpbee_connect_info()
            self.assertEqual(cfg["userid"], "live_user")
            self.assertEqual(cfg["brokerid"], "0001")
            self.assertEqual(cfg["td_address"], "tcp://127.0.0.1:20002")
            self.assertEqual(cfg["md_address"], "tcp://127.0.0.1:20001")

    def test_dotenv_does_not_override_existing_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            dotenv_file = Path(tmp) / ".env"
            dotenv_file.write_text(
                "TUSHARE_TOKEN=from_dotenv\nEMQUANT_USERNAME='u1'\nEMQUANT_PASSWORD=\"p1\"\nTQ_USERNAME=tq_u\nTQ_PASSWORD=tq_p\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ, {"TUSHARE_TOKEN": "from_env"}, clear=True
            ):
                load_dotenv(dotenv_file)
                self.assertEqual(get_tushare_token(), "from_env")
                self.assertEqual(get_emquant_credentials(), ("u1", "p1"))
                self.assertEqual(get_tqsdk_credentials(), ("tq_u", "tq_p"))


if __name__ == "__main__":
    unittest.main()
