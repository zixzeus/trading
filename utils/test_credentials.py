import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from utils.credentials import (
    get_ctpbee_connect_info,
    get_emquant_credentials,
    get_pyctp_config,
    get_tushare_token,
    load_dotenv,
)


class CredentialsTest(unittest.TestCase):
    def test_simnow_requires_secrets_and_supports_alt_userid(self):
        with patch.dict(os.environ, {"CTP_ENV": "simnow"}, clear=True), patch(
            "utils.credentials.load_dotenv"
        ):
            with self.assertRaises(RuntimeError):
                get_ctpbee_connect_info()

        env = {
            "CTP_ENV": "simnow",
            "CTP_SIM_BROKER_ID": "0000",
            "CTP_SIM_USERID": "sim_primary",
            "CTP_SIM_USERID_ALT": "sim_secondary",
            "CTP_SIM_PASSWORD": "sim_password",
            "CTP_SIM_MD_ADDRESS": "tcp://127.0.0.1:10001",
            "CTP_SIM_TD_ADDRESS": "tcp://127.0.0.1:10002",
            "CTP_SIM_APPID": "mock_sim_app",
            "CTP_SIM_AUTH_CODE": "mock_sim_auth",
            "CTP_SIM_PRODUCT_INFO": "mock_sim_prod",
        }
        with patch.dict(os.environ, env, clear=True), patch(
            "utils.credentials.load_dotenv"
        ):
            primary = get_ctpbee_connect_info()
            self.assertEqual(primary["userid"], "sim_primary")
            self.assertEqual(primary["brokerid"], "0000")
            self.assertEqual(primary["appid"], "mock_sim_app")

            alt = get_ctpbee_connect_info(use_alt_userid=True)
            self.assertEqual(alt["userid"], "sim_secondary")

    def test_live_and_backup_front_selection(self):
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
            "CTP_LIVE_MD_ADDRESS_BACKUP": "tcp://127.0.0.2:20001",
            "CTP_LIVE_TD_ADDRESS_BACKUP": "tcp://127.0.0.2:20002",
            "CTP_LIVE_APPID": "mock_live_app",
            "CTP_LIVE_AUTH_CODE": "mock_live_auth",
            "CTP_LIVE_PRODUCT_INFO": "mock_live_prod",
        }
        with patch.dict(os.environ, live_env, clear=True), patch(
            "utils.credentials.load_dotenv"
        ):
            cfg = get_pyctp_config()
            self.assertEqual(cfg["investor"], "live_user")
            self.assertEqual(cfg["broker"], "0001")
            self.assertEqual(cfg["front_trade"], "tcp://127.0.0.1:20002")
            self.assertEqual(cfg["front_quote"], "tcp://127.0.0.1:20001")

            backup_cfg = get_pyctp_config(use_backup_front=True)
            self.assertEqual(backup_cfg["front_trade"], "tcp://127.0.0.2:20002")
            self.assertEqual(backup_cfg["front_quote"], "tcp://127.0.0.2:20001")

    def test_dotenv_does_not_override_existing_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            dotenv_file = Path(tmp) / ".env"
            dotenv_file.write_text(
                "TUSHARE_TOKEN=from_dotenv\nEMQUANT_USERNAME='u1'\nEMQUANT_PASSWORD=\"p1\"\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ, {"TUSHARE_TOKEN": "from_env"}, clear=True
            ):
                load_dotenv(dotenv_file)
                self.assertEqual(get_tushare_token(), "from_env")
                self.assertEqual(get_emquant_credentials(), ("u1", "p1"))


if __name__ == "__main__":
    unittest.main()
