from datetime import datetime, timedelta
import math
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st
from astral import Observer
from astral.sun import night
from astral.moon import moonrise, moonset, phase


TIMEZONE = "Asia/Tokyo"
API_URL = "https://api.open-meteo.com/v1/forecast"


# 予報キャッシュは従来どおり30分
FORECAST_CACHE_SECONDS = 1800

# Open-Meteo モデル更新メタデータ
MODEL_META_BASE_URL = (
    "https://api.open-meteo.com/data/"
    "{model_id}/static/meta.json"
)

# 現在アプリで直接指定しているモデルの更新周期。
# メタデータ取得時の妥当性確認にも使う。
MODEL_EXPECTED_UPDATE_SECONDS = {
    "jma_msm": 3 * 60 * 60,
    "ecmwf_ifs": 6 * 60 * 60,
}

# Open-Meteoは更新反映後さらに10分待つことを推奨
MODEL_UPDATE_SAFETY_MINUTES = 10

# 最良窓として色を付ける最低ライン
# 2モデルのうち晴れている方の平均総雲量が
# この値以下なら候補として表示
MIN_CHANCE_CLOUD = 60

MODELS = {
    "MSM": "jma_msm",
    "ECMWF": "ecmwf_ifs",
}

VARIABLES = [
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "precipitation",
    "wind_speed_10m",
]

LABELS = {
    "cloud_cover": "総雲量 %",
    "cloud_cover_low": "下層雲 %",
    "cloud_cover_mid": "中層雲 %",
    "cloud_cover_high": "上層雲 %",
    "precipitation": "降水 mm",
    "wind_speed_10m": "風速 km/h",
}


# -----------------------------
# 地点マスター
# -----------------------------
locations = pd.read_csv("locations.csv")
locations = locations[
    locations["enabled"] == True
].copy()

region_by_spot = dict(
    zip(
        locations["spot_name"],
        locations["region"],
    )
)


# -----------------------------
# API取得
# -----------------------------

# -----------------------------
# モデル更新メタデータ
# -----------------------------
@st.cache_data(ttl=60, show_spinner=False)
def fetch_model_metadata(model_id):
    # 使用中の予報データと同じモデルIDの
    # Open-Meteo更新メタデータを取得する。
    # 失敗しても雲予報本体は止めない。
    try:
        response = requests.get(
            MODEL_META_BASE_URL.format(
                model_id=model_id
            ),
            timeout=10,
        )
        response.raise_for_status()

        data = response.json()

        if not isinstance(data, dict):
            return None

        # 別系統の同名データを誤って表示しないため、
        # 更新周期が大きく違う場合は採用しない。
        expected = (
            MODEL_EXPECTED_UPDATE_SECONDS.get(
                model_id
            )
        )

        actual = data.get(
            "update_interval_seconds"
        )

        if (
            expected is not None
            and actual is not None
        ):
            try:
                actual_value = float(actual)

                if abs(
                    actual_value - expected
                ) > 60:
                    return None

            except (TypeError, ValueError):
                return None

        return data

    except (
        requests.RequestException,
        ValueError,
        TypeError,
    ):
        return None


def epoch_to_local(value, tz):
    if value is None:
        return None

    try:
        return datetime.fromtimestamp(
            float(value),
            tz=ZoneInfo("UTC"),
        ).astimezone(tz)

    except (
        TypeError,
        ValueError,
        OSError,
    ):
        return None


def format_model_time(value):
    if value is None:
        return "—"

    return (
        f"{value.month}/{value.day} "
        f"{value.strftime('%H:%M')}"
    )


def format_wait_time(target, now):
    if target is None:
        return ""

    seconds = (
        target - now
    ).total_seconds()

    if seconds <= 0:
        return "今"

    minutes = max(
        1,
        math.ceil(seconds / 60),
    )

    if minutes < 60:
        return f"あと約{minutes}分"

    hours = minutes // 60
    rest = minutes % 60

    if rest == 0:
        return f"あと約{hours}時間"

    return (
        f"あと約{hours}時間"
        f"{rest}分"
    )


def build_model_timing(
    samples,
    now,
    tz,
):
    # 各地点のキャッシュ済み予報に記録した
    # メタデータから、画面表示用の時刻を作る。
    if not samples:
        return None

    fetched_times = []
    valid = []

    for sample in samples:
        fetched_at = epoch_to_local(
            sample.get("fetched_at_epoch"),
            tz,
        )

        if fetched_at is not None:
            fetched_times.append(fetched_at)

        metadata = (
            sample.get("metadata")
            or {}
        )

        run_time = epoch_to_local(
            metadata.get(
                "last_run_initialisation_time"
            ),
            tz,
        )

        availability = epoch_to_local(
            metadata.get(
                "last_run_availability_time"
            ),
            tz,
        )

        try:
            interval = float(
                metadata.get(
                    "update_interval_seconds"
                )
            )
        except (TypeError, ValueError):
            interval = None

        if (
            run_time is not None
            and availability is not None
            and interval is not None
            and interval > 0
        ):
            valid.append({
                "run_time": run_time,
                "availability": availability,
                "interval": interval,
            })

    latest_fetch = (
        max(fetched_times)
        if fetched_times
        else None
    )

    if not valid:
        return {
            "run_text": "—",
            "availability": None,
            "latest_fetch": latest_fetch,
            "next_run": None,
            "next_availability": None,
            "recheck": None,
            "mixed": False,
        }

    latest = max(
        valid,
        key=lambda x: x["run_time"],
    )

    unique_runs = sorted({
        item["run_time"]
        for item in valid
    })

    mixed = len(unique_runs) > 1

    if mixed:
        run_text = (
            f"{format_model_time(unique_runs[0])}"
            "〜"
            f"{format_model_time(unique_runs[-1])}"
            "（地点間で混在）"
        )
    else:
        run_text = format_model_time(
            latest["run_time"]
        )

    interval_delta = timedelta(
        seconds=latest["interval"]
    )

    next_run = (
        latest["run_time"]
        + interval_delta
    )

    # 実際の前回API反映時刻に更新周期を足す。
    # モデル側の処理遅延もある程度織り込める。
    next_availability = (
        latest["availability"]
        + interval_delta
    )

    model_ready = (
        next_availability
        + timedelta(
            minutes=
                MODEL_UPDATE_SAFETY_MINUTES
        )
    )

    # 既存の30分キャッシュは変更しない。
    # 新モデルが反映済みでもキャッシュ中なら
    # 古い予報が返るため、遅い方を再確認目安にする。
    cache_ready = (
        latest_fetch
        + timedelta(
            seconds=
                FORECAST_CACHE_SECONDS
        )
        if latest_fetch is not None
        else None
    )

    if cache_ready is None:
        recheck = model_ready
    else:
        recheck = max(
            model_ready,
            cache_ready,
        )

    return {
        "run_text": run_text,
        "availability":
            latest["availability"],
        "latest_fetch": latest_fetch,
        "next_run": next_run,
        "next_availability":
            next_availability,
        "recheck": recheck,
        "mixed": mixed,
    }


@st.cache_data(ttl=FORECAST_CACHE_SECONDS, show_spinner=False)
def fetch_forecast(
    latitude,
    longitude,
    model_id,
    start_date,
    end_date,
):
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(VARIABLES),
        "models": model_id,
        "timezone": TIMEZONE,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=20,
    )
    response.raise_for_status()

    fetched_at_epoch = datetime.now(
        ZoneInfo("UTC")
    ).timestamp()

    model_metadata = (
        fetch_model_metadata(model_id)
    )

    df = pd.DataFrame(
        response.json()["hourly"]
    )

    df["time"] = pd.to_datetime(
        df["time"]
    )

    df.attrs["fetched_at_epoch"] = (
        fetched_at_epoch
    )
    df.attrs["model_metadata"] = (
        model_metadata
    )

    return df


# -----------------------------
# 降水確率取得
# -----------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_precip_probability(
    latitude,
    longitude,
    start_date,
    end_date,
):
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": "precipitation_probability",
        "timezone": TIMEZONE,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=20,
    )
    response.raise_for_status()

    df = pd.DataFrame(
        response.json()["hourly"]
    )

    df["time"] = pd.to_datetime(
        df["time"]
    )

    return df


# -----------------------------
# 夜間ウィンドウ
# -----------------------------
def get_night_window(
    latitude,
    longitude,
    selected_date,
    tz,
):
    observer = Observer(
        latitude=latitude,
        longitude=longitude,
    )

    night_start, night_end = night(
        observer,
        date=selected_date,
        tzinfo=tz,
    )

    target_start = pd.Timestamp(
        night_start.replace(tzinfo=None)
    )

    target_end = pd.Timestamp(
        night_end.replace(tzinfo=None)
    )

    return (
        night_start,
        night_end,
        target_start,
        target_end,
    )


def filter_night(
    df,
    target_start,
    target_end,
):
    return df[
        (df["time"] >= target_start)
        & (df["time"] <= target_end)
    ].copy()


def prepare_numeric(df):
    work = df.copy()

    for column in VARIABLES:
        work[column] = pd.to_numeric(
            work[column],
            errors="coerce",
        )

    return work


# -----------------------------
# MSM + ECMWF 共通窓
# -----------------------------
def find_best_common_window(
    msm_df,
    ecmwf_df,
    window_hours,
):
    msm = prepare_numeric(msm_df)
    ecmwf = prepare_numeric(ecmwf_df)

    merged = pd.merge(
        msm,
        ecmwf,
        on="time",
        how="outer",
        suffixes=("_msm", "_ecmwf"),
    ).sort_values("time").reset_index(drop=True)

    if len(merged) < window_hours:
        return None

    candidates = []

    for i in range(
        len(merged) - window_hours + 1
    ):
        window = merged.iloc[
            i:i + window_hours
        ]

        msm_valid = (
            window["cloud_cover_msm"]
            .notna()
            .all()
        )

        ecmwf_valid = (
            window["cloud_cover_ecmwf"]
            .notna()
            .all()
        )

        # どちらのモデルも3時間を
        # カバーできない窓は判定不可
        if not msm_valid and not ecmwf_valid:
            continue

        msm_total = (
            window["cloud_cover_msm"].mean()
            if msm_valid
            else None
        )

        ecmwf_total = (
            window["cloud_cover_ecmwf"].mean()
            if ecmwf_valid
            else None
        )

        msm_low = (
            window["cloud_cover_low_msm"].mean()
            if msm_valid
            else None
        )

        ecmwf_low = (
            window["cloud_cover_low_ecmwf"].mean()
            if ecmwf_valid
            else None
        )

        # -----------------------------
        # 2モデル揃っている場合
        # -----------------------------
        if msm_valid and ecmwf_valid:

            model_count = 2

            if msm_total <= ecmwf_total:
                chance_model = "MSM"
                chance_cloud = msm_total
                chance_low = msm_low
            else:
                chance_model = "ECMWF"
                chance_cloud = ecmwf_total
                chance_low = ecmwf_low

            model_gap = (
                window["cloud_cover_msm"]
                - window["cloud_cover_ecmwf"]
            ).abs().mean()

        # -----------------------------
        # MSMのみ
        # -----------------------------
        elif msm_valid:

            model_count = 1
            chance_model = "MSM"
            chance_cloud = msm_total
            chance_low = msm_low
            model_gap = None

        # -----------------------------
        # ECMWFのみ
        # -----------------------------
        else:

            model_count = 1
            chance_model = "ECMWF"
            chance_cloud = ecmwf_total
            chance_low = ecmwf_low
            model_gap = None


        # 利用可能なモデルだけで
        # 参考用の最大下層雲を計算
        low_values = [
            value
            for value in [
                msm_low,
                ecmwf_low,
            ]
            if (
                value is not None
                and not pd.isna(value)
            )
        ]

        max_low = (
            max(low_values)
            if low_values
            else None
        )


        # 利用可能なモデルだけで降水量を見る
        precip_values = []

        if msm_valid:
            value = window[
                "precipitation_msm"
            ].max()

            if not pd.isna(value):
                precip_values.append(value)

        if ecmwf_valid:
            value = window[
                "precipitation_ecmwf"
            ].max()

            if not pd.isna(value):
                precip_values.append(value)

        precipitation = (
            max(precip_values)
            if precip_values
            else None
        )


        # 利用可能なモデルだけで最大風速
        wind_values = []

        if msm_valid:
            wind_values.extend(
                window[
                    "wind_speed_10m_msm"
                ].dropna().tolist()
            )

        if ecmwf_valid:
            wind_values.extend(
                window[
                    "wind_speed_10m_ecmwf"
                ].dropna().tolist()
            )

        max_wind = (
            max(wind_values)
            if wind_values
            else None
        )


        candidates.append({
            "index": i,
            "start": window.iloc[0]["time"],
            "end": (
                window.iloc[-1]["time"]
                + timedelta(hours=1)
            ),
            "times": set(
                window["time"].tolist()
            ),
            "msm_total": msm_total,
            "ecmwf_total": ecmwf_total,
            "chance_cloud": chance_cloud,
            "chance_model": chance_model,
            "chance_low": chance_low,
            "model_gap": model_gap,
            "model_count": model_count,
            "max_low": max_low,
            "precipitation": precipitation,
            "max_wind": max_wind,
        })


    if not candidates:
        return None


    # 最良窓の定義は従来どおり：
    # 晴天側モデルの3時間平均雲量が
    # 最も少ない窓を選ぶ。
    #
    # 同率時のみ、
    # 2モデルならモデル差、
    # その後に下層雲で比較する。
    def candidate_key(x):

        gap_sort = (
            x["model_gap"]
            if x["model_gap"] is not None
            else 999
        )

        low_sort = (
            x["chance_low"]
            if (
                x["chance_low"] is not None
                and not pd.isna(
                    x["chance_low"]
                )
            )
            else 999
        )

        return (
            x["chance_cloud"],
            gap_sort,
            low_sort,
        )


    best = min(
        candidates,
        key=candidate_key,
    )


    best["qualifies"] = (
        best["chance_cloud"]
        <= MIN_CHANCE_CLOUD
    )


    # -----------------------------
    # 窓の前後傾向
    # -----------------------------
    chance_series = merged[
        [
            "cloud_cover_msm",
            "cloud_cover_ecmwf",
        ]
    ].min(
        axis=1,
        skipna=True,
    )

    # 両方欠損している行だけNaNに戻す
    both_missing = (
        merged["cloud_cover_msm"].isna()
        & merged["cloud_cover_ecmwf"].isna()
    )

    chance_series[
        both_missing
    ] = float("nan")


    i = best["index"]

    window_chance = chance_series.iloc[
        i:i + window_hours
    ].mean()

    before = chance_series.iloc[
        max(0, i - 2):i
    ].dropna()

    after = chance_series.iloc[
        i + window_hours:
        i + window_hours + 2
    ].dropna()

    comments = []

    if len(before) > 0:
        before_mean = before.mean()

        if before_mean >= window_chance + 15:
            comments.append("窓に向け改善")

        elif before_mean <= window_chance - 15:
            comments.append("窓に向け悪化")

    if len(after) > 0:
        after_mean = after.mean()

        if after_mean >= window_chance + 15:
            comments.append("窓後に悪化")

        elif after_mean <= window_chance - 15:
            comments.append("窓後に改善")

    best["trend"] = (
        "・".join(comments)
        if comments
        else "大きな変化なし"
    )

    return best


def agreement_label(gap):
    if gap is None or pd.isna(gap):
        return "-"

    # 暫定値。スコア設計時に調整する
    if gap <= 15:
        return "高"
    elif gap <= 30:
        return "中"
    else:
        return "低"


# -----------------------------
# 最良3hの降水確率
# -----------------------------
def get_window_rain_probability(
    probability_df,
    best_window,
):
    if best_window is None:
        return None

    work = probability_df.copy()

    work["precipitation_probability"] = pd.to_numeric(
        work["precipitation_probability"],
        errors="coerce",
    )

    selected = work[
        work["time"].isin(
            best_window["times"]
        )
    ]

    values = selected[
        "precipitation_probability"
    ].dropna()

    if len(values) == 0:
        return None

    return float(values.max())


# -----------------------------
# 絶対スコア
# -----------------------------
def calculate_score(
    best_window,
    rain_probability,
):
    if best_window is None:
        return None

    if rain_probability is None:
        return None

    cloud = best_window[
        "chance_cloud"
    ]

    low = best_window[
        "chance_low"
    ]

    gap = best_window[
        "model_gap"
    ]

    model_count = best_window.get(
        "model_count",
        2,
    )

    if (
        pd.isna(cloud)
        or pd.isna(low)
    ):
        return None


    # 下層雲：
    # 20%まで減点なし
    # 100%で最大20点減点
    low_penalty = max(
        0,
        (low - 20) / 80 * 20,
    )

    low_penalty = min(
        low_penalty,
        20,
    )


    # モデル関連ペナルティ
    if model_count >= 2:

        if gap is None or pd.isna(gap):
            return None

        # 15ptまで減点なし
        # 100ptで最大25点減点
        model_penalty = max(
            0,
            (gap - 15) / 85 * 25,
        )

        model_penalty = min(
            model_penalty,
            25,
        )

    else:

        # MSMまたはECMWFの
        # 片方しか存在しない場合
        model_penalty = 10


    # 降水確率：
    # 10%まで減点なし
    # 100%で最大30点減点
    rain_penalty = max(
        0,
        (rain_probability - 10)
        / 90 * 30,
    )

    rain_penalty = min(
        rain_penalty,
        30,
    )


    score = (
        100
        - cloud
        - low_penalty
        - model_penalty
        - rain_penalty
    )

    return max(
        0,
        min(100, score),
    )


def generate_comment(
    best_window,
    rain_probability,
):
    if best_window is None:
        return "判定不可"

    parts = []

    model_count = best_window.get(
        "model_count",
        2,
    )

    if model_count == 1:
        parts.append(
            f"{best_window['chance_model']}のみ"
        )


    # 前後の時間推移
    trend = best_window.get(
        "trend",
        "大きな変化なし",
    )

    parts.append(trend)


    # 降水確率
    if (
        rain_probability is not None
        and not pd.isna(rain_probability)
    ):
        parts.append(
            f"降水確率{rain_probability:.0f}%"
        )


    # 最良3時間内の最大風速
    max_wind = best_window.get(
        "max_wind"
    )

    if (
        max_wind is not None
        and not pd.isna(max_wind)
    ):
        parts.append(
            f"最大風速{max_wind:.0f}km/h"
        )

    return "／".join(parts)


# -----------------------------
# 時刻ごとの雲量リスク
# -----------------------------
def get_hourly_risk(
    msm_df,
    ecmwf_df,
):
    msm = prepare_numeric(msm_df)
    ecmwf = prepare_numeric(ecmwf_df)

    merged = pd.merge(
        msm[
            ["time", "cloud_cover"]
        ],
        ecmwf[
            ["time", "cloud_cover"]
        ],
        on="time",
        how="outer",
        suffixes=("_msm", "_ecmwf"),
    )

    values = {}
    gaps = {}

    for _, row in merged.iterrows():

        time = row["time"]

        msm_cloud = row[
            "cloud_cover_msm"
        ]

        ecmwf_cloud = row[
            "cloud_cover_ecmwf"
        ]


        # 両モデルあり
        if (
            not pd.isna(msm_cloud)
            and not pd.isna(ecmwf_cloud)
        ):
            values[time] = round(
                min(
                    msm_cloud,
                    ecmwf_cloud,
                )
            )

            gaps[time] = abs(
                msm_cloud
                - ecmwf_cloud
            )


        # MSMのみ
        elif not pd.isna(msm_cloud):

            values[time] = round(
                msm_cloud
            )

            # None = 単一モデル
            gaps[time] = None


        # ECMWFのみ
        elif not pd.isna(ecmwf_cloud):

            values[time] = round(
                ecmwf_cloud
            )

            # None = 単一モデル
            gaps[time] = None


        # 両方なし
        else:

            values[time] = None
            gaps[time] = None


    return values, gaps



# -----------------------------
# 月相
# -----------------------------
def get_moon_phase_info(selected_date):

    phase_value = float(
        phase(selected_date)
    )

    illumination = (
        1
        - math.cos(
            2
            * math.pi
            * phase_value
            / 28.0
        )
    ) / 2 * 100

    if (
        phase_value < 1.75
        or phase_value >= 26.25
    ):
        emoji = "🌑"
        label = "新月"

    elif phase_value < 5.25:
        emoji = "🌒"
        label = "満ちていく三日月"

    elif phase_value < 8.75:
        emoji = "🌓"
        label = "上弦"

    elif phase_value < 12.25:
        emoji = "🌔"
        label = "満ちていく月"

    elif phase_value < 15.75:
        emoji = "🌕"
        label = "満月"

    elif phase_value < 19.25:
        emoji = "🌖"
        label = "欠けていく月"

    elif phase_value < 22.75:
        emoji = "🌗"
        label = "下弦"

    else:
        emoji = "🌘"
        label = "欠けていく三日月"

    return {
        "phase": phase_value,
        "illumination": illumination,
        "emoji": emoji,
        "label": label,
    }


# -----------------------------
# 月出・月入イベント
# -----------------------------
def get_moon_events(
    observer,
    selected_date,
    tz,
):
    events = []

    for offset in [-1, 0, 1, 2]:

        event_date = (
            selected_date
            + timedelta(days=offset)
        )

        try:
            rise = moonrise(
                observer,
                date=event_date,
                tzinfo=tz,
            )
        except Exception:
            rise = None

        try:
            setting = moonset(
                observer,
                date=event_date,
                tzinfo=tz,
            )
        except Exception:
            setting = None

        if rise is not None:
            events.append(
                (rise, "rise")
            )

        if setting is not None:
            events.append(
                (setting, "set")
            )

    return sorted(
        events,
        key=lambda x: x[0],
    )


def moon_is_above_at(
    events,
    target_time,
):
    previous_events = [
        event
        for event in events
        if event[0] <= target_time
    ]

    if previous_events:
        return (
            previous_events[-1][1]
            == "rise"
        )

    future_events = [
        event
        for event in events
        if event[0] > target_time
    ]

    if future_events:
        return (
            future_events[0][1]
            == "set"
        )

    return False


def moon_state_for_hour(
    events,
    start_time,
    end_time,
):
    above_at_start = moon_is_above_at(
        events,
        start_time,
    )

    events_inside = [
        event
        for event in events
        if (
            start_time
            < event[0]
            < end_time
        )
    ]

    if events_inside:
        return "transition"

    if above_at_start:
        return "above"

    return "below"


# -----------------------------
# 全撮影地点共通の月条件
# -----------------------------
def build_moon_context(
    locations,
    selected_date,
    tz,
    hour_times,
):
    events_by_spot = {}

    all_rises = []
    all_sets = []

    event_window_start = datetime(
        selected_date.year,
        selected_date.month,
        selected_date.day,
        12,
        0,
        tzinfo=tz,
    )

    next_date = (
        selected_date
        + timedelta(days=1)
    )

    event_window_end = datetime(
        next_date.year,
        next_date.month,
        next_date.day,
        12,
        0,
        tzinfo=tz,
    )

    for _, location in locations.iterrows():

        observer = Observer(
            latitude=float(
                location["latitude"]
            ),
            longitude=float(
                location["longitude"]
            ),
        )

        events = get_moon_events(
            observer,
            selected_date,
            tz,
        )

        events_by_spot[
            location["spot_name"]
        ] = events

        for event_time, event_type in events:

            if not (
                event_window_start
                <= event_time
                < event_window_end
            ):
                continue

            if event_type == "rise":
                all_rises.append(event_time)

            elif event_type == "set":
                all_sets.append(event_time)

    statuses = {}

    for time_value in hour_times:

        start_time = (
            time_value
            .to_pydatetime()
            .replace(tzinfo=tz)
        )

        end_time = (
            start_time
            + timedelta(hours=1)
        )

        spot_states = []

        for events in events_by_spot.values():

            spot_states.append(
                moon_state_for_hour(
                    events,
                    start_time,
                    end_time,
                )
            )

        if (
            spot_states
            and all(
                state == "below"
                for state in spot_states
            )
        ):
            statuses[time_value] = "dark"

        elif (
            spot_states
            and all(
                state == "above"
                for state in spot_states
            )
        ):
            statuses[time_value] = "moon"

        else:
            statuses[time_value] = "transition"

    return {
        "statuses": statuses,
        "rises": all_rises,
        "sets": all_sets,
    }


def format_event_range(events):

    if not events:
        return "なし"

    earliest = min(events)
    latest = max(events)

    if (
        earliest.strftime("%H:%M")
        == latest.strftime("%H:%M")
    ):
        return earliest.strftime("%H:%M")

    return (
        f"{earliest.strftime('%H:%M')}"
        f"〜"
        f"{latest.strftime('%H:%M')}"
    )


# -----------------------------
# 画面
# -----------------------------
st.set_page_config(
    page_title="星景遠征 雲予報比較",
    layout="wide",
)

st.title("🌌 星景遠征 雲予報比較")

tz = ZoneInfo(TIMEZONE)
today = datetime.now(tz).date()

selected_date = st.date_input(
    "予報を見る夜",
    value=today,
)

api_start_date = selected_date
api_end_date = (
    selected_date
    + timedelta(days=1)
)


# -----------------------------
# 全地点比較
# -----------------------------
st.subheader("全地点比較")

st.caption(
    "時間セルの数字＝その時刻のMSM / ECMWFの"
    "うち少ない方の総雲量（%）。"
    " 数字の色：黒＝モデル差15pt以下、"
    "橙＝16〜35pt、赤＝36pt以上、グレー＝単一モデル。"
    " 🟩 最良3時間窓　🟦 最良2時間窓。"
    f" 晴天側平均が{MIN_CHANCE_CLOUD}%を超える窓は"
    "最良でも色を付けません。"
)

# 実データ取得後に内容を入れる。
# 表示位置は全地点比較の上部に固定。
model_timing_container = st.container()

model_timing_samples = {
    "MSM": [],
    "ECMWF": [],
}

location_results = []
all_hour_times = set()

best_3h_times = {}
best_2h_times = {}
hourly_gaps = {}


with st.spinner(
    "全地点の予報を取得しています..."
):

    for _, location in locations.iterrows():

        name = location["spot_name"]

        latitude = float(
            location["latitude"]
        )

        longitude = float(
            location["longitude"]
        )

        (
            night_start,
            night_end,
            target_start,
            target_end,
        ) = get_night_window(
            latitude,
            longitude,
            selected_date,
            tz,
        )

        try:
            msm_df = fetch_forecast(
                latitude,
                longitude,
                MODELS["MSM"],
                api_start_date,
                api_end_date,
            )

            ecmwf_df = fetch_forecast(
                latitude,
                longitude,
                MODELS["ECMWF"],
                api_start_date,
                api_end_date,
            )

            for model_name, model_df in [
                ("MSM", msm_df),
                ("ECMWF", ecmwf_df),
            ]:
                fetched_at_epoch = (
                    model_df.attrs.get(
                        "fetched_at_epoch"
                    )
                )

                if fetched_at_epoch is not None:
                    model_timing_samples[
                        model_name
                    ].append({
                        "fetched_at_epoch":
                            fetched_at_epoch,
                        "metadata":
                            model_df.attrs.get(
                                "model_metadata"
                            ),
                    })

            msm_df = filter_night(
                msm_df,
                target_start,
                target_end,
            )

            ecmwf_df = filter_night(
                ecmwf_df,
                target_start,
                target_end,
            )

            hourly_risk, hourly_gap = get_hourly_risk(
                msm_df,
                ecmwf_df,
            )

            hourly_gaps[name] = hourly_gap

            all_hour_times.update(
                hourly_risk.keys()
            )

            best_3h = find_best_common_window(
                msm_df,
                ecmwf_df,
                3,
            )

            best_2h = find_best_common_window(
                msm_df,
                ecmwf_df,
                2,
            )

            probability_df = fetch_precip_probability(
                latitude,
                longitude,
                api_start_date,
                api_end_date,
            )

            probability_df = filter_night(
                probability_df,
                target_start,
                target_end,
            )

            rain_probability = (
                get_window_rain_probability(
                    probability_df,
                    best_3h,
                )
            )

            score = calculate_score(
                best_3h,
                rain_probability,
            )

            best_3h_times[name] = (
                best_3h["times"]
                if (
                    best_3h
                    and best_3h["qualifies"]
                )
                else set()
            )

            best_2h_times[name] = (
                best_2h["times"]
                if (
                    best_2h
                    and best_2h["qualifies"]
                )
                else set()
            )

            location_results.append({
                "name": name,
                "night": (
                    f"{night_start.strftime('%H:%M')}"
                    f"〜"
                    f"{night_end.strftime('%H:%M')}"
                ),
                "hourly_risk": hourly_risk,
                "best_3h": best_3h,
                "best_2h": best_2h,
                "rain_probability": rain_probability,
                "score": score,
            })

        except Exception:
            best_3h_times[name] = set()
            best_2h_times[name] = set()
            hourly_gaps[name] = {}

            location_results.append({
                "name": name,
                "night": (
                    f"{night_start.strftime('%H:%M')}"
                    f"〜"
                    f"{night_end.strftime('%H:%M')}"
                ),
                "hourly_risk": {},
                "best_3h": None,
                "best_2h": None,
                "rain_probability": None,
                "score": None,
            })


# -----------------------------
# 使用中モデル時刻・次回更新
# -----------------------------
with model_timing_container:
    st.markdown("#### 🕒 予報更新")

    now_jst = datetime.now(tz)

    for model_name in [
        "MSM",
        "ECMWF",
    ]:
        timing = build_model_timing(
            model_timing_samples[
                model_name
            ],
            now_jst,
            tz,
        )

        if timing is None:
            st.markdown(
                f"**{model_name}**　"
                "使用中 **—**"
                " ｜ 次回更新 **—**"
                " ｜ 再確認 **—**"
            )
            continue

        run_text = timing["run_text"]

        availability_text = (
            format_model_time(
                timing["availability"]
            )
        )

        fetch_text = format_model_time(
            timing["latest_fetch"]
        )

        next_run_text = format_model_time(
            timing["next_run"]
        )

        next_available_text = (
            format_model_time(
                timing[
                    "next_availability"
                ]
            )
        )

        recheck = timing["recheck"]

        if recheck is None:
            recheck_text = "—"

        elif now_jst >= recheck:
            recheck_text = (
                "今（更新確認可）"
            )

        else:
            recheck_text = (
                f"{format_model_time(recheck)}以降"
                f"（{format_wait_time(recheck, now_jst)}）"
            )

        st.markdown(
            f"**{model_name}**　"
            f"使用中 **{run_text} run**"
            f" ｜ API反映 {availability_text}"
            f" ｜ アプリ取得 {fetch_text}"
            f"  \n次回 **{next_run_text} run**"
            f" → API反映目安 "
            f"**{next_available_text}頃**"
            f" ｜ 再確認 "
            f"**{recheck_text}**"
        )

    st.caption(
        "run＝その予報計算の基準時刻。"
        "「使用中」は、この画面の雲量データを取得した時点のrunです。"
        "次回API反映は直近の反映時刻＋通常更新周期から算出した目安。"
        f"Open-Meteoの反映差を考慮して{MODEL_UPDATE_SAFETY_MINUTES}分待ち、"
        "さらに既存の30分予報キャッシュが切れる時刻も考慮して"
        "「再確認」を表示しています。"
    )


# -----------------------------
# 時間軸を全地点共通にする
# -----------------------------
hour_times = sorted(
    all_hour_times
)

# -----------------------------
# 月条件
# -----------------------------
moon_context = build_moon_context(
    locations,
    selected_date,
    tz,
    hour_times,
)

moon_statuses = moon_context[
    "statuses"
]

moon_phase_info = get_moon_phase_info(
    selected_date
)

moon_symbols = {
    "dark": "🌑",
    "moon": "🌙",
    "transition": "◐",
}

hour_label_by_time = {}

for time in hour_times:

    moon_status = moon_statuses.get(
        time,
        "transition",
    )

    symbol = moon_symbols[
        moon_status
    ]

    hour_label_by_time[
        time
    ] = (
        f"{symbol} {time.hour}時"
    )


hour_columns = [
    hour_label_by_time[time]
    for time in hour_times
]

label_to_time = {
    hour_label_by_time[time]: time
    for time in hour_times
}


# -----------------------------
# 月条件表示
# -----------------------------
st.markdown(
    "#### 🌙 月条件"
)

st.caption(
    f"{moon_phase_info['emoji']} "
    f"{moon_phase_info['label']} "
    f"｜照明率 約{moon_phase_info['illumination']:.0f}% "
    f"｜月出 {format_event_range(moon_context['rises'])} "
    f"｜月入 {format_event_range(moon_context['sets'])}"
)

st.caption(
    "時間ヘッダー："
    "🌑＝その1時間を通して全登録地点で月が地平線下 "
    "／ 🌙＝全登録地点で月が地平線上 "
    "／ ◐＝月出・月入または地点差あり。"
    "雲量判定とは独立しています。"
)


# -----------------------------
# 1つの統合表を作る
# -----------------------------
table_rows = []

for result in location_results:

    name = result["name"]
    best_3h = result["best_3h"]

    row = {
        "撮影地": name,
        "エリア": region_by_spot.get(
            name,
            "",
        ),
        "スコア": result["score"],
        "夜間": result["night"],
    }

    # 時刻別リスク
    for time in hour_times:

        label = hour_label_by_time[
            time
        ]

        value = result[
            "hourly_risk"
        ].get(time)

        row[label] = value

    # 右側の3時間窓判定値
    if best_3h:

        row["3h MSM%"] = (
            round(best_3h["msm_total"])
            if best_3h["msm_total"] is not None
            else None
        )

        row["3h ECMWF%"] = (
            round(best_3h["ecmwf_total"])
            if best_3h["ecmwf_total"] is not None
            else None
        )

        row["3h 下層%"] = (
            round(best_3h["chance_low"])
            if best_3h["max_low"]
            is not None
            else None
        )

        row["モデル差pt"] = (
            round(best_3h["model_gap"])
            if best_3h["model_gap"] is not None
            else None
        )

        row["一致度"] = agreement_label(
            best_3h["model_gap"]
        )

        row["3h最大降水%"] = (
            round(result["rain_probability"])
            if (
                result["rain_probability"]
                is not None
                and not pd.isna(
                    result["rain_probability"]
                )
            )
            else None
        )

        row["コメント"] = generate_comment(
            best_3h,
            result["rain_probability"],
        )

    else:

        row["3h MSM%"] = None
        row["3h ECMWF%"] = None
        row["3h 下層%"] = None
        row["モデル差pt"] = None
        row["一致度"] = "-"
        row["3h最大降水%"] = None
        row["コメント"] = "判定不可"

    table_rows.append(row)


summary = pd.DataFrame(
    table_rows
)

summary = summary.set_index(
    "撮影地"
)


# -----------------------------
# セル色
# -----------------------------
def style_windows(row):

    styles = [
        ""
        for _ in row.index
    ]

    location_name = row.name

    three_hour_times = (
        best_3h_times.get(
            location_name,
            set(),
        )
    )

    two_hour_times = (
        best_2h_times.get(
            location_name,
            set(),
        )
    )

    location_gaps = (
        hourly_gaps.get(
            location_name,
            {},
        )
    )

    for i, column in enumerate(
        row.index
    ):

        # --------------------------------
        # スコア：背景色4段階
        # --------------------------------
        if column == "スコア":

            value = row[column]

            if pd.isna(value):
                continue

            if value >= 80:
                background = "#86efac"

            elif value >= 65:
                background = "#d9f99d"

            elif value >= 50:
                background = "#fde68a"

            else:
                background = "#fecaca"

            styles[i] = (
                f"background-color: {background};"
                "color: #172033;"
                "font-weight: 800;"
            )

        # --------------------------------
        # 時間セル
        # --------------------------------
        elif column in label_to_time:

            time = label_to_time[column]

            gap = location_gaps.get(
                time
            )

            if (
                gap is None
                or pd.isna(gap)
            ):
                text_color = "#9ca3af"

            elif gap <= 15:
                text_color = "#172033"

            elif gap <= 35:
                text_color = "#d97706"

            else:
                text_color = "#dc2626"

            background = ""

            if time in two_hour_times:
                background = (
                    "background-color: #dbeafe;"
                    "font-weight: 700;"
                )

            elif time in three_hour_times:
                background = (
                    "background-color: #dcfce7;"
                    "font-weight: 700;"
                )

            styles[i] = (
                background
                + f"color: {text_color};"
            )

        # --------------------------------
        # 3h 下層雲
        # --------------------------------
        elif column == "3h 下層%":

            value = row[column]

            if pd.isna(value):
                continue

            if value <= 20:
                color = "#2563eb"

            elif value <= 50:
                color = "#d97706"

            else:
                color = "#dc2626"

            styles[i] = (
                f"color: {color};"
                "font-weight: 700;"
            )

        # --------------------------------
        # モデル差
        # --------------------------------
        elif column == "モデル差pt":

            value = row[column]

            if pd.isna(value):
                continue

            if value <= 15:
                color = "#172033"

            elif value <= 35:
                color = "#d97706"

            else:
                color = "#dc2626"

            styles[i] = (
                f"color: {color};"
                "font-weight: 700;"
            )

        # --------------------------------
        # 3h最大降水確率
        # --------------------------------
        elif column == "3h最大降水%":

            value = row[column]

            if pd.isna(value):
                continue

            if value <= 10:
                color = "#2563eb"

            elif value <= 30:
                color = "#d97706"

            else:
                color = "#dc2626"

            styles[i] = (
                f"color: {color};"
                "font-weight: 700;"
            )

    return styles


# -----------------------------
# 数字フォーマット
# -----------------------------
formatters = {}

formatters["スコア"] = (
    lambda x:
    "—"
    if pd.isna(x)
    else f"{x:.0f}"
)

for column in hour_columns:
    formatters[column] = (
        lambda x:
        "—"
        if pd.isna(x)
        else f"{x:.0f}"
    )

for column in [
    "3h MSM%",
    "3h ECMWF%",
    "3h 下層%",
    "モデル差pt",
]:
    formatters[column] = (
        lambda x:
        "—"
        if pd.isna(x)
        else f"{x:.0f}"
    )



formatters["3h最大降水%"] = (
    lambda x:
    "—"
    if pd.isna(x)
    else f"{x:.0f}"
)


styled_summary = (
    summary.style
    .apply(
        style_windows,
        axis=1,
    )
    .format(
        formatters,
        na_rep="—",
    )
)


st.dataframe(
    styled_summary,
    width="stretch",
    height=560,
)


st.caption(
    "スコアは最良3時間窓を対象とした絶対評価。"
    "時間セルは晴天側の総雲量、文字色はモデル乖離。"
    "右側は最良3時間のMSM / ECMWF総雲量、"
    "下層雲、モデル差、最良3時間内の最大降水確率を表示しています。"
)


# -----------------------------
# 地点詳細
# -----------------------------
st.divider()
st.subheader("地点詳細")

location_name = st.selectbox(
    "詳細を見る撮影地",
    locations["spot_name"].tolist(),
)

location = locations[
    locations["spot_name"]
    == location_name
].iloc[0]

latitude = float(
    location["latitude"]
)

longitude = float(
    location["longitude"]
)

(
    night_start,
    night_end,
    target_start,
    target_end,
) = get_night_window(
    latitude,
    longitude,
    selected_date,
    tz,
)

st.caption(
    "天文薄明を除いた撮影判定時間："
    f"{night_start.strftime('%H:%M')} 〜 "
    f"翌 {night_end.strftime('%H:%M')}"
)


# -----------------------------
# 詳細比較表
# -----------------------------
rows = []

for model_name, model_id in MODELS.items():

    df = fetch_forecast(
        latitude,
        longitude,
        model_id,
        api_start_date,
        api_end_date,
    )

    df = filter_night(
        df,
        target_start,
        target_end,
    )

    df = df.set_index("time")

    for variable, label in LABELS.items():

        row = {
            "モデル・項目":
                f"{model_name} {label}"
        }

        for time, value in df[
            variable
        ].items():

            row[
                f"{time.hour}時"
            ] = value

        rows.append(row)


comparison = pd.DataFrame(
    rows
)

comparison = comparison.set_index(
    "モデル・項目"
)

st.dataframe(
    comparison,
    width="stretch",
)
