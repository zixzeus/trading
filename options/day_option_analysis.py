import requests
import akshare as ak

# --- Requests Monkey-Patch to bypass bot detection ---
# Use a thread-local session or just individual requests to avoid session issues in threads
_original_post = requests.post
_original_get = requests.get

def patched_post(url, *args, **kwargs):
    headers = kwargs.get("headers", {}).copy() # Use a copy to avoid side effects

    # Force modern browser headers
    headers["User-Agent"] = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36"
    headers["Accept"] = "application/json, text/javascript, */*; q=0.01"
    headers["Accept-Language"] = "zh-CN,zh;q=0.9,en;q=0.8"

    if "dce.com.cn" in url:
        headers["Referer"] = "http://www.dce.com.cn/publicweb/quotesdata/dayQuotesCh.html"
        headers["X-Requested-With"] = "XMLHttpRequest"
        headers["Origin"] = "http://www.dce.com.cn"
    elif "gfex.com.cn" in url:
        headers["Referer"] = "http://www.gfex.com.cn/gfex/rihq/hqsj_tjsj.shtml"
        headers["Origin"] = "http://www.gfex.com.cn"

    kwargs["headers"] = headers

    try:
        response = _original_post(url, *args, **kwargs)
        if response.status_code == 412:
            # Try once more with a temporary session if we get 412
            with requests.Session() as s:
                s.get("http://www.dce.com.cn/publicweb/quotesdata/dayQuotesCh.html", headers=headers, timeout=5)
                return s.post(url, *args, **kwargs)
        return response
    except Exception as e:
        print(f"Request Error for {url}: {e}")
        raise

def patched_get(url, *args, **kwargs):
    headers = kwargs.get("headers", {}).copy()
    headers["User-Agent"] = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36"
    kwargs["headers"] = headers
    return _original_get(url, *args, **kwargs)

requests.post = patched_post
requests.get = patched_get
# --- End Patch ---

try:
    from akshare.option.option_commodity import (
        option_hist_dce,
        option_hist_czce,
        option_hist_shfe,
        option_hist_gfex,
        option_vol_shfe,
        option_vol_gfex
    )
except ImportError:
    pass

if __package__:
    from .calculator import VolCalculator, ImVolCalculator
else:
    from calculator import VolCalculator, ImVolCalculator
import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import QuantLib as ql
import numpy as np
import pandas as pd
import concurrent.futures
import os
import datetime
import threading

_DCE_TQ_CACHE_LOCK = threading.Lock()
_DCE_TQ_CACHE: dict[str, dict[str, pd.DataFrame]] = {}

_DCE_SYMBOL_TO_PROD = {
    "玉米期权": "c",
    "豆粕期权": "m",
    "铁矿石期权": "i",
    "液化石油气期权": "pg",
    "聚乙烯期权": "l",
    "聚氯乙烯期权": "v",
    "聚丙烯期权": "pp",
    "棕榈油期权": "p",
    "黄大豆1号期权": "a",
    "黄大豆2号期权": "b",
    "豆油期权": "y",
    "乙二醇期权": "eg",
    "苯乙烯期权": "eb",
    "鸡蛋期权": "jd",
    "玉米淀粉期权": "cs",
    "生猪期权": "lh",
    "原木期权": "lg",
}


def _fetch_all_dce_via_tqsdk(trade_date_yyyymmdd: str) -> dict[str, pd.DataFrame]:
    """Fallback fetcher via TqSdk + Black-76 Delta when dce.com.cn blocks with HTTP 412."""
    with _DCE_TQ_CACHE_LOCK:
        if trade_date_yyyymmdd in _DCE_TQ_CACHE:
            return _DCE_TQ_CACHE[trade_date_yyyymmdd]

        import time
        from scipy.special import ndtr
        from tqsdk import TqApi, TqAuth
        from utils.credentials import get_tqsdk_credentials
        from options.quant_system.symbol_mapper import parse_option_symbol

        target_iso = f"{trade_date_yyyymmdd[:4]}-{trade_date_yyyymmdd[4:6]}-{trade_date_yyyymmdd[6:8]}"
        u, p = get_tqsdk_credentials()
        api = TqApi(auth=TqAuth(u, p))
        by_prod: dict[str, list[dict]] = {v: [] for v in _DCE_SYMBOL_TO_PROD.values()}
        try:
            dce_opts = [
                s for s in api.query_quotes(ins_class="OPTION", exchange_id="DCE", expired=False)
                if (po := parse_option_symbol(s)) and po.product.lower() in by_prod
            ]
            # Filter liquid / active contracts via symbol info
            info_frames = []
            for i in range(0, len(dce_opts), 200):
                info_frames.append(api.query_symbol_info(dce_opts[i : i + 200]))
            info_df = pd.concat(info_frames, ignore_index=True) if info_frames else pd.DataFrame()
            if not info_df.empty:
                info_df = info_df.loc[pd.to_numeric(info_df["pre_open_interest"], errors="coerce").fillna(0) >= 10].reset_index(drop=True)
                opt_syms = info_df["instrument_id"].astype(str).tolist()
                und_syms = sorted({parse_option_symbol(s).tq_underlying for s in opt_syms if parse_option_symbol(s)})

                all_syms = und_syms + opt_syms
                quotes = {}
                for i in range(0, len(all_syms), 300):
                    batch = all_syms[i : i + 300]
                    q_list = api.get_quote_list(batch)
                    api.wait_update(deadline=time.time() + 1.5)
                    for sym, q in zip(batch, q_list):
                        quotes[sym] = q

                und_px_map: dict[str, float] = {}
                for usym in und_syms:
                    q = quotes.get(usym)
                    if q is not None:
                        px = float(q.last_price) if np.isfinite(q.last_price) and q.last_price > 0 else float(q.pre_settlement or q.pre_close or 0.0)
                        if px > 0:
                            und_px_map[usym] = px

                ref_dt = pd.to_datetime(target_iso)
                for _, inf in info_df.iterrows():
                    sym = str(inf["instrument_id"])
                    po = parse_option_symbol(sym)
                    q = quotes.get(sym)
                    if not po or q is None or po.tq_underlying not in und_px_map:
                        continue
                    F = und_px_map[po.tq_underlying]
                    px = float(q.close) if np.isfinite(q.close) and q.close > 0 else (
                        float(q.last_price) if np.isfinite(q.last_price) and q.last_price > 0 else float(q.pre_settlement or q.pre_close or 0.0)
                    )
                    if not np.isfinite(px) or px <= 0:
                        continue
                    exp_ts = float(inf.get("expire_datetime", np.nan))
                    if not np.isfinite(exp_ts) or exp_ts <= 0:
                        continue
                    exp_dt = pd.to_datetime(exp_ts, unit="s")
                    T = max((exp_dt - ref_dt).days / 365.0, 1.0 / 365.0)
                    K = float(po.strike)
                    is_call = po.right == "C"
                    # Quick Newton/bisection Black-76 IV -> Delta
                    lo, hi = 0.02, 2.50
                    r = 0.018
                    disc = float(np.exp(-r * T))
                    sign = 1.0 if is_call else -1.0
                    for _ in range(24):
                        mid = 0.5 * (lo + hi)
                        vst = mid * float(np.sqrt(T))
                        d1 = float(np.log(F / K)) / vst + 0.5 * vst
                        d2 = d1 - vst
                        theo = disc * sign * (F * float(ndtr(sign * d1)) - K * float(ndtr(sign * d2)))
                        if theo > px:
                            hi = mid
                        else:
                            lo = mid
                    sigma = 0.5 * (lo + hi)
                    vst = sigma * float(np.sqrt(T))
                    d1 = float(np.log(F / K)) / vst + 0.5 * vst
                    delta = disc * (float(ndtr(d1)) if is_call else float(ndtr(d1) - 1.0))
                    by_prod[po.product.lower()].append({
                        "商品名称": sym,
                        "合约名称": po.native_contract,
                        "收盘价": px,
                        "结算价": float(q.settlement) if np.isfinite(q.settlement) and q.settlement > 0 else px,
                        "成交量": int(q.volume) if np.isfinite(q.volume) else 0,
                        "持仓量": int(q.open_interest) if np.isfinite(q.open_interest) else int(inf.get("pre_open_interest", 0) or 0),
                        "Delta": round(delta, 4),
                    })
        finally:
            api.close()

        res = {k: pd.DataFrame(rows) for k, rows in by_prod.items()}
        _DCE_TQ_CACHE[trade_date_yyyymmdd] = res
        return res

class OptionData:
    market_list = []
    target = None
    exchange_name = None

    def __init__(self, symbol, trade_date):
        self._symbol = symbol
        self._trade_date = trade_date
        self._part_1, self._part_2 = self.get_data()
        self._contract_code = None

    @property
    def symbol(self):
        return self._symbol

    @symbol.setter
    def symbol(self, symbol):
        self._symbol = symbol

    @property
    def trade_date(self):
        return self._trade_date

    @trade_date.setter
    def trade_date(self, trade_date):
        self._trade_date = trade_date

    @property
    def contract_code(self):
        return self._contract_code

    @contract_code.setter
    def contract_code(self, contract_code):
        self._contract_code = contract_code

    def get_data(self):
        pass

    def select_contract(self, contract_name):
        self.contract_code = contract_name
        sub_df = self.part_1[self.part_1["合约名称"].str.contains(contract_name)]
        return sub_df

    @staticmethod
    def select_at_the_money(df, option_type):
        valid_df = df[df["Delta"].notna() & df["收盘价"].notna() & (df["收盘价"] > 0)]
        if valid_df.empty:
            return None
        if option_type == ql.Option.Call:
            idx = (valid_df["Delta"] - 0.5).abs().idxmin()
            return valid_df.loc[idx]
        elif option_type == ql.Option.Put:
            idx = (valid_df["Delta"] + 0.5).abs().idxmin()
            return valid_df.loc[idx]

    def add_pl_ratio(self):
        if self.contract_code is None:
            return None
        con_df = self.select_contract(self.contract_code).copy()
        if con_df.empty:
            return None
        con_df["收盘价"] = pd.to_numeric(con_df["收盘价"], errors="coerce")
        con_df = con_df[con_df["收盘价"].notna() & (con_df["收盘价"] > 0)].copy()
        if con_df.empty:
            return None
        con_df["pl_ratio"] = 0.0
        con_df["expected_return"] = 0.0
        con_df["kelly"] = 0.0

        call_df = self.select_option(con_df, option_type=ql.Option.Call)
        if not call_df.empty:
            call_at_the_money = self.select_at_the_money(call_df, ql.Option.Call)
            if call_at_the_money is not None:
                call_at_the_price = float(call_at_the_money["收盘价"])
                for index, row in call_df.iterrows():
                    close_price = float(row["收盘价"])
                    pl_ratio = call_at_the_price / close_price if close_price > 0 else 0.0
                    con_df.loc[index, "pl_ratio"] = pl_ratio
                    con_df.loc[index, "expected_return"] = row["Delta"] * pl_ratio
                    con_df.loc[index, "kelly"] = 0.0 if pl_ratio == 0 else (row["Delta"] - (1 - row["Delta"]) / pl_ratio)

        put_df = self.select_option(con_df, option_type=ql.Option.Put)
        if not put_df.empty:
            put_at_the_money = self.select_at_the_money(put_df, ql.Option.Put)
            if put_at_the_money is not None:
                put_at_the_price = float(put_at_the_money["收盘价"])
                for index, row in put_df.iterrows():
                    close_price = float(row["收盘价"])
                    pl_ratio = put_at_the_price / close_price if close_price > 0 else 0.0
                    con_df.loc[index, "pl_ratio"] = pl_ratio
                    con_df.loc[index, "expected_return"] = row["Delta"] * pl_ratio
                    con_df.loc[index, "kelly"] = 0.0 if pl_ratio == 0 else (row["Delta"] + (1 + row["Delta"]) / pl_ratio)

        return con_df

    @staticmethod
    def select_option(df, option_type):
        if option_type == ql.Option.Call:
            return df[(df["Delta"].notna()) & (df["Delta"] > 0)]
        elif option_type == ql.Option.Put:
            return df[(df["Delta"].notna()) & (df["Delta"] < 0)]

    @classmethod
    def traversal(cls, trade_date):
        cls.target = pd.DataFrame()

        for option in cls.market_list:
            try:
                data = cls(symbol=option, trade_date=trade_date)

                if data._part_1.empty or data._part_2.empty:
                    print(f"警告: {option} 在 {trade_date} 没有数据")
                    continue

                for index, row in data._part_2.iterrows():
                    option_name = row["合约系列"]
                    if pd.isna(option_name) or not str(option_name).strip():
                        continue
                    data.contract_code = str(option_name).strip()
                    con_df = data.add_pl_ratio()
                    if con_df is not None and not con_df.empty:
                        selected_df = con_df[(con_df["expected_return"] < -1) | (con_df["expected_return"] > 1)]
                        if not selected_df.empty:
                            cls.target = pd.concat([cls.target, selected_df], ignore_index=True)
            except Exception as e:
                print(f"处理 {option} 时出错: {e}")
                continue

    @property
    def part_1(self):
        return self._part_1

    @property
    def part_2(self):
        return self._part_2


class DCEOptionData(OptionData):
    market_list = ["玉米期权", "豆粕期权", "铁矿石期权", "液化石油气期权", "聚乙烯期权", "聚氯乙烯期权",
    "聚丙烯期权", "棕榈油期权", "黄大豆1号期权", "黄大豆2号期权", "豆油期权", "乙二醇期权", "苯乙烯期权",
    "鸡蛋期权", "玉米淀粉期权", "生猪期权", "原木期权"]
    target = None
    exchange_name = "DCE"

    def get_data(self):
        try:
            self._part_1 = option_hist_dce(symbol=self.symbol, date=self.trade_date)
        except Exception as exc:
            if "412" in str(exc) or "反爬虫" in str(exc):
                prod = _DCE_SYMBOL_TO_PROD.get(self.symbol)
                tq_map = _fetch_all_dce_via_tqsdk(self.trade_date)
                self._part_1 = tq_map.get(prod, pd.DataFrame()).copy()
            else:
                raise

        if self._part_1.empty:
            self._part_2 = pd.DataFrame()
            return self._part_1, self._part_2

        self._part_1.rename(columns={"合约": "合约名称"}, inplace=True)
        if "收盘价" in self._part_1.columns:
            self._part_1["收盘价"] = pd.to_numeric(self._part_1["收盘价"], errors="coerce")
        if "结算价" in self._part_1.columns:
            settle = pd.to_numeric(self._part_1["结算价"], errors="coerce")
            self._part_1["收盘价"] = self._part_1["收盘价"].fillna(settle)
        if "Delta" in self._part_1.columns:
            self._part_1["Delta"] = pd.to_numeric(self._part_1["Delta"], errors="coerce")

        self._part_2 = self._part_1["合约名称"].str.extract(r"([a-zA-Z]+[0-9]+)").dropna().drop_duplicates()
        self._part_2.columns = ["合约系列"]
        self._part_2.reset_index(inplace=True, drop=True)
        return self._part_1, self._part_2


class SHFEOptionData(OptionData):
    market_list = ["原油期权", "铜期权", "天胶期权", "丁二烯橡胶期权", "黄金期权", "白银期权", "铝期权", "锌期权",
                   "铅期权", "螺纹钢期权", "镍期权", "锡期权", "铸造铝合金期权", "氧化铝期权"]
    target = None
    exchange_name = "SHFE"

    def get_data(self):
        self._part_1 = option_hist_shfe(symbol=self.symbol, date=self.trade_date)
        self._part_2 = option_vol_shfe(symbol=self.symbol, date=self.trade_date)

        if self._part_1.empty:
            return self._part_1, self._part_2

        self._part_1.rename(columns={"合约代码": "合约名称", "德尔塔": "Delta"}, inplace=True)
        if "收盘价" in self._part_1.columns:
            self._part_1["收盘价"] = pd.to_numeric(self._part_1["收盘价"], errors="coerce")
        if "结算价" in self._part_1.columns:
            settle = pd.to_numeric(self._part_1["结算价"], errors="coerce")
            self._part_1["收盘价"] = self._part_1["收盘价"].fillna(settle)
        if "Delta" in self._part_1.columns:
            self._part_1["Delta"] = pd.to_numeric(self._part_1["Delta"], errors="coerce")

        if not self._part_2.empty and "合约系列" in self._part_2.columns:
            self._part_2["合约系列"] = self._part_2["合约系列"].astype(str).str.rstrip()
            self._part_2 = self._part_2[~self._part_2["合约系列"].isin(["小计", "合计"])]
        return self._part_1, self._part_2


class CZCEOptionData(OptionData):
    market_list = ["白糖期权", "棉花期权", "甲醇期权", "PTA期权", "动力煤期权", "菜籽粕期权", "菜籽油期权",
    "花生期权", "对二甲苯期权", "烧碱期权", "纯碱期权", "短纤期权", "锰硅期权", "硅铁期权", "尿素期权", "苹果期权", "红枣期权",
    "玻璃期权", "瓶片期权"]
    target = None
    exchange_name = "CZCE"

    def get_data(self):
        try:
            self._part_1 = option_hist_czce(symbol=self.symbol, date=self.trade_date)
        except Exception:
            self._part_1 = pd.DataFrame()
            self._part_2 = pd.DataFrame()
            return self._part_1, self._part_2

        if self._part_1 is None or self._part_1.empty:
            self._part_1 = pd.DataFrame()
            self._part_2 = pd.DataFrame()
            return self._part_1, self._part_2

        self._part_1.columns = [col.rstrip() for col in self._part_1.columns]
        self._part_1.rename(columns={"合约代码": "合约名称", "今收盘": "收盘价", "DELTA": "Delta"}, inplace=True)

        if "Delta" in self._part_1.columns:
            self._part_1["Delta"] = pd.to_numeric(self._part_1["Delta"], errors="coerce")
        if "收盘价" in self._part_1.columns:
            self._part_1["收盘价"] = pd.to_numeric(self._part_1["收盘价"], errors="coerce")
        if "今结算" in self._part_1.columns:
            settle = pd.to_numeric(self._part_1["今结算"], errors="coerce")
            self._part_1["收盘价"] = self._part_1["收盘价"].where(self._part_1["收盘价"] > 0, settle)

        self._part_2 = pd.DataFrame()
        if "合约名称" in self._part_1.columns:
            self._part_2["合约系列"] = (
                self._part_1["合约名称"].astype(str).str.extract(r"([A-Z]+\d+)")[0].dropna().drop_duplicates().reset_index(drop=True)
            )
        return self._part_1, self._part_2


class GFEXOptionData(OptionData):
    market_list = ["工业硅", "碳酸锂", "多晶硅"]
    target = None
    exchange_name = "GFEX"

    def get_data(self):
        self._part_1 = option_hist_gfex(symbol=self.symbol, date=self.trade_date)
        self._part_2 = option_vol_gfex(symbol=self.symbol, date=self.trade_date)

        if self._part_1 is None:
            self._part_1 = pd.DataFrame()
        if self._part_2 is None:
            self._part_2 = pd.DataFrame()

        if not self._part_1.empty:
            if "收盘价" in self._part_1.columns:
                self._part_1["收盘价"] = pd.to_numeric(self._part_1["收盘价"], errors="coerce")
            if "结算价" in self._part_1.columns:
                settle = pd.to_numeric(self._part_1["结算价"], errors="coerce")
                self._part_1["收盘价"] = self._part_1["收盘价"].fillna(settle)
            if "Delta" in self._part_1.columns:
                self._part_1["Delta"] = pd.to_numeric(self._part_1["Delta"], errors="coerce")
        return self._part_1, self._part_2


def fetch_data_from_exchange(exchange, trade_date):
    print(f"Fetching data from {exchange.exchange_name}...")
    exchange.traversal(trade_date=trade_date)
    return exchange.target, exchange.exchange_name


def _resolve_latest_published_trade_date() -> str:
    """Return latest trading day whose EOD option settlement tables are published (< today before 16:00 CST)."""
    now = datetime.datetime.now()
    cutoff_date = now.date() if now.hour >= 16 else (now.date() - datetime.timedelta(days=1))
    cal_fn = getattr(ak, "calendar_trade_date_hist_sina", None) or getattr(ak, "tool_trade_date_hist_sina", None)
    if cal_fn is not None:
        trade_date_df = cal_fn()
        col = "trade_date" if "trade_date" in trade_date_df.columns else trade_date_df.columns[0]
        dates = pd.to_datetime(trade_date_df[col]).dt.date
        valid = dates[dates <= cutoff_date]
        if not valid.empty:
            return valid.iloc[-1].strftime("%Y%m%d")
    return cutoff_date.strftime("%Y%m%d")


def fetch_all_data():
    try:
        last_trade_date = _resolve_latest_published_trade_date()
    except Exception as e:
        print(f"获取交易日历失败: {e}，将使用上一自然日作为后备")
        last_trade_date = (datetime.date.today() - datetime.timedelta(days=1)).strftime("%Y%m%d")

    print(f"设定分析日期为最近已发布日终行情的交易日: {last_trade_date}")

    exchanges = [SHFEOptionData, CZCEOptionData, DCEOptionData, GFEXOptionData]
    trade_dates = [last_trade_date for _ in range(len(exchanges))]

    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)

    with concurrent.futures.ThreadPoolExecutor() as executor:
        results = executor.map(fetch_data_from_exchange, exchanges, trade_dates)

    for result in results:
        print(result[0])
        output_path = os.path.join(data_dir, f"{result[1]}_{trade_dates[0]}.xlsx")

        if result[0] is not None and not result[0].empty:
            result[0].to_excel(output_path)
            print(f"数据已保存到: {output_path}")
        else:
            print(f"警告: {result[1]} 没有符合条件的数据，跳过保存")


if __name__ == "__main__":
    fetch_all_data()
    # trade_date = "20241015"
    # CZCEOptionData.traversal(trade_date=trade_date)
    # print(CZCEOptionData.target)
    # CZCEOptionData.target.to_excel(f"../data/CZCE_{trade_date}.xlsx", index=False)

    # SHFEOptionData.traversal(trade_date="20241008")
    # print(SHFEOptionData.target)
    # SHFEOptionData.target.to_excel("../data/SHFE_Shit_target.xlsx", index=False)

    # DCEOptionData.traversal(trade_date=trade_date)
    # print(DCEOptionData.target)
    # DCEOptionData.target.to_excel("../data/DCE_target1008.xlsx", index=False)

    # GFEXOptionData.traversal(trade_date="20240910")
    # print(GFEXOptionData.target)
    # GFEXOptionData.target.to_excel("../data/GFEX_target.xlsx", index=False)

# option_commodity_contract_table_sina_df = ak.option_commodity_contract_table_sina(symbol="豆粕期权", contract="m2501")
# print(option_commodity_contract_table_sina_df)


# print("看涨合约买量求和")
# print(option_commodity_contract_table_sina_df["看涨合约-买量"].sum())


# option_commodity_hist_sina_df = ak.option_commodity_hist_sina(symbol="m2411C3350")
# print(option_commodity_hist_sina_df)
