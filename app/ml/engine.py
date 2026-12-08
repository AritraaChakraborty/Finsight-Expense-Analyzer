import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta

SEED_TRAINING_DATA = [
    ("UPI SWIGGY ORDER", "Food & Dining"),
    ("ZOMATO ONLINE FOOD", "Food & Dining"),
    ("DOMINOS PIZZA", "Food & Dining"),
    ("STARBUCKS COFFEE", "Food & Dining"),
    ("KFC RESTAURANT", "Food & Dining"),
    ("UBER INDIA RIDES", "Transport"),
    ("OLA CABS TRIP", "Transport"),
    ("IRCTC RAIL CONNECT", "Transport"),
    ("INDIGO AIRLINES", "Transport"),
    ("HPCL PETROL PUMP", "Transport"),
    ("BLINKIT GROCERIES", "Groceries"),
    ("ZEPTO INSTANT DELIVERY", "Groceries"),
    ("BIGBASKET SUPERMARKET", "Groceries"),
    ("DMART RETAIL", "Groceries"),
    ("AMAZON PAY INDIA", "Shopping"),
    ("FLIPKART INTERNET", "Shopping"),
    ("MYNTRA DESIGNS", "Shopping"),
    ("CROMA ELECTRONICS", "Shopping"),
    ("NETFLIX COM SUBSCRIPTION", "Subscriptions"),
    ("SPOTIFY INDIA", "Subscriptions"),
    ("YOUTUBE PREMIUM", "Subscriptions"),
    ("APPLE SERVICES ICLOUD", "Subscriptions"),
    ("CESC ELECTRICITY BILL", "Utilities & Bills"),
    ("JIO FIBER POSTPAID", "Utilities & Bills"),
    ("AIRTEL BROADBAND", "Utilities & Bills"),
    ("BESCOM POWER", "Utilities & Bills"),
    ("APOLLO PHARMACY", "Health"),
    ("1MG HEALTHCARE", "Health"),
    ("CULT FIT GYM", "Health"),
    ("BOOKMYSHOW TICKETS", "Entertainment"),
    ("PVR INOX CINEMAS", "Entertainment"),
    ("STEAM GAMES PURCHASE", "Entertainment"),
]


def clean_merchant_text(text: str) -> str:
    text = text.upper()
    text = re.sub(r"UPI/(DR|CR)/\d+/", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^A-Z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_ngrams(text: str) -> list[str]:
    cleaned = clean_merchant_text(text)
    words = cleaned.split()
    tokens = list(words)
    for w in words:
        padded = f"<{w}>"
        for n in (3, 4, 5):
            if len(padded) >= n:
                tokens.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return tokens


class FinSightMLEngine:
    def __init__(self):
        self.class_token_counts: dict[str, Counter] = defaultdict(Counter)
        self.class_totals: Counter = Counter()
        self.class_docs: Counter = Counter()
        self.vocab: set[str] = set()
        self.total_docs = 0
        self.train(extra_samples=[])

    def train(self, extra_samples: list[tuple[str, str]]):
        """Trains a Word + Character N-Gram Multinomial Naive Bayes classifier."""
        self.class_token_counts = defaultdict(Counter)
        self.class_totals = Counter()
        self.class_docs = Counter()
        self.vocab = set()

        dataset = SEED_TRAINING_DATA + extra_samples
        self.total_docs = len(dataset)

        for desc, category in dataset:
            tokens = _extract_ngrams(desc)
            self.class_docs[category] += 1
            for tok in tokens:
                self.class_token_counts[category][tok] += 1
                self.class_totals[category] += 1
                self.vocab.add(tok)

    def predict_categories(self, descriptions: list[str]) -> list[tuple[str, float]]:
        vocab_size = max(len(self.vocab), 1)
        categories = list(self.class_docs.keys())
        results = []

        for desc in descriptions:
            tokens = _extract_ngrams(desc)
            log_scores = {}
            for cat in categories:
                log_prob = math.log(self.class_docs[cat] / self.total_docs)
                denom = self.class_totals[cat] + vocab_size
                for tok in tokens:
                    count = self.class_token_counts[cat][tok]
                    log_prob += math.log((count + 1.0) / denom)
                log_scores[cat] = log_prob

            max_log = max(log_scores.values())
            exp_scores = {c: math.exp(s - max_log) for c, s in log_scores.items()}
            total_exp = sum(exp_scores.values())
            probs = {c: v / total_exp for c, v in exp_scores.items()}

            best_cat = max(probs, key=probs.get)
            results.append((best_cat, round(probs[best_cat], 3)))

        return results

    def detect_anomalies(self, amounts: list[float]) -> list[bool]:
        """Flags extreme statistical spending outliers using Tukey's IQR fence."""
        if len(amounts) < 10:
            return [False] * len(amounts)

        sorted_vals = sorted(amounts)
        n = len(sorted_vals)
        q1 = sorted_vals[n // 4]
        q3 = sorted_vals[(3 * n) // 4]
        iqr = q3 - q1

        if iqr > 0:
            upper_fence = q3 + 3.0 * iqr
        else:
            mean_val = statistics.mean(amounts)
            std_val = statistics.stdev(amounts)
            upper_fence = mean_val + 2.5 * std_val

        return [bool(amt > upper_fence) for amt in amounts]

    def detect_recurring(self, records: list[dict]) -> list[bool]:
        """Flags merchants appearing in >= 2 distinct months with consistent amounts."""
        if not records:
            return []

        grouped: dict[str, list[tuple[str, float]]] = defaultdict(list)
        cleaned_names = []
        for rec in records:
            c_name = clean_merchant_text(rec["description"])
            cleaned_names.append(c_name)
            month_key = rec["date"][:7]
            grouped[c_name].append((month_key, rec["amount"]))

        recurring_merchants = set()
        for name, entries in grouped.items():
            distinct_months = {m for m, _ in entries}
            amts = [a for _, a in entries]
            if len(distinct_months) >= 2:
                spread = statistics.stdev(amts) if len(amts) > 1 else 0.0
                if spread < 50.0:
                    recurring_merchants.add(name)

        return [bool(name in recurring_merchants) for name in cleaned_names]

    def forecast_next_30_days(self, records: list[dict]) -> dict:
        """Forecasts next 30 days of spending using Ordinary Least Squares trend + weekday effects."""
        if not records:
            return {"projected_30d_total": 0.0, "daily_forecast": []}

        daily_totals: dict[str, float] = defaultdict(float)
        for rec in records:
            daily_totals[rec["date"]] += rec["amount"]

        min_date = datetime.strptime(min(daily_totals.keys()), "%Y-%m-%d")
        max_date = datetime.strptime(max(daily_totals.keys()), "%Y-%m-%d")
        total_days = (max_date - min_date).days + 1

        series = []
        for i in range(total_days):
            cur = min_date + timedelta(days=i)
            key = cur.strftime("%Y-%m-%d")
            series.append((i, cur.weekday(), daily_totals.get(key, 0.0)))

        if len(series) < 14:
            avg_daily = statistics.mean(y for _, _, y in series)
            return {"projected_30d_total": round(avg_daily * 30, 2), "daily_forecast": []}

        # Fit OLS linear trend y = intercept + slope * day_idx
        xs = [x for x, _, _ in series]
        ys = [y for _, _, y in series]
        x_mean = statistics.mean(xs)
        y_mean = statistics.mean(ys)
        denom = sum((x - x_mean) ** 2 for x in xs) or 1.0
        slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
        intercept = y_mean - slope * x_mean

        # Compute residual average per day of week (0=Mon .. 6=Sun)
        dow_residuals: dict[int, list[float]] = defaultdict(list)
        for x, dow, y in series:
            dow_residuals[dow].append(y - (intercept + slope * x))
        dow_bias = {dow: statistics.mean(res) for dow, res in dow_residuals.items()}

        last_idx = xs[-1]
        daily_forecast = []
        total_projected = 0.0

        for step in range(1, 31):
            f_date = max_date + timedelta(days=step)
            pred = intercept + slope * (last_idx + step) + dow_bias.get(f_date.weekday(), 0.0)
            pred = round(max(pred, 0.0), 2)
            total_projected += pred
            daily_forecast.append({"date": f_date.strftime("%Y-%m-%d"), "predicted_spend": pred})

        return {
            "projected_30d_total": round(total_projected, 2),
            "daily_forecast": daily_forecast,
        }