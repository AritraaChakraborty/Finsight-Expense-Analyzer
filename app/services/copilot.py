import math
import re
import sqlite3
from collections import Counter

INTENT_EXAMPLES = {
    "total_spend": [
        "what is my total spending",
        "how much money did i spend overall",
        "total expenses so far",
        "sum of all transactions",
    ],
    "top_categories": [
        "what are my top spending categories",
        "where does most of my money go",
        "category breakdown of expenses",
        "highest spending category",
    ],
    "category_spend": [
        "how much did i spend on food and dining",
        "total groceries expense",
        "how much on transport and travel",
        "shopping expenses",
        "utilities and bills cost",
        "health and entertainment spending",
    ],
    "merchant_search": [
        "how much did i spend on swiggy",
        "total zomato orders",
        "amazon spending",
        "uber rides cost",
        "blinkit transactions",
    ],
    "anomalies": [
        "show unusual expenses",
        "are there any spending anomalies",
        "weird or suspicious charges",
        "unexpected spending spikes",
    ],
    "subscriptions": [
        "what are my recurring subscriptions",
        "monthly recurring bills",
        "auto renewals and subscriptions",
        "netflix spotify recurring charges",
    ],
    "biggest_expense": [
        "what was my biggest single expense",
        "most expensive purchase",
        "largest transactions",
        "top 5 highest expenses",
    ],
    "monthly_trend": [
        "how much do i spend per month",
        "monthly spending trend",
        "compare my expenses month by month",
    ],
    "saving_tips": [
        "how can i save money",
        "where should i cut my expenses",
        "give me budget advice",
        "how to reduce spending",
    ],
}

CATEGORY_KEYWORDS = {
    "Food & Dining": ["food", "dining", "restaurant", "swiggy", "zomato", "pizza", "coffee"],
    "Transport": ["transport", "travel", "uber", "ola", "cab", "petrol", "fuel", "train", "irctc", "flight"],
    "Groceries": ["grocery", "groceries", "blinkit", "zepto", "supermarket", "dmart", "bigbasket"],
    "Shopping": ["shopping", "amazon", "flipkart", "myntra", "clothes", "electronics", "croma"],
    "Subscriptions": ["subscription", "subscriptions", "netflix", "spotify", "youtube", "icloud"],
    "Utilities & Bills": ["utility", "utilities", "bill", "bills", "electricity", "internet", "wifi", "jio", "airtel"],
    "Health": ["health", "medical", "pharmacy", "medicine", "doctor", "gym", "apollo"],
    "Entertainment": ["entertainment", "movie", "movies", "cinema", "bookmyshow", "games"],
}

KNOWN_MERCHANTS = [
    "swiggy", "zomato", "uber", "ola", "blinkit", "zepto", "amazon",
    "flipkart", "netflix", "spotify", "jio", "apollo", "bookmyshow", "irctc", "croma"
]

STOPWORDS = {"what", "is", "my", "how", "much", "did", "i", "on", "the", "are", "of", "to", "for", "a", "in"}


def _tokenize(text_str: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", text_str.lower()) if w not in STOPWORDS]
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


class LocalFinancialCopilot:
    def __init__(self):
        self.docs: list[tuple[str, dict[str, float]]] = []
        df_counts: Counter = Counter()

        raw_docs = []
        for intent, examples in INTENT_EXAMPLES.items():
            for ex in examples:
                tokens = _tokenize(ex)
                raw_docs.append((intent, Counter(tokens)))
                for tok in set(tokens):
                    df_counts[tok] += 1

        n_docs = len(raw_docs)
        self.idf = {tok: math.log((n_docs + 1) / (df + 1)) + 1.0 for tok, df in df_counts.items()}

        for intent, tf in raw_docs:
            vec = {tok: count * self.idf.get(tok, 1.0) for tok, count in tf.items()}
            self.docs.append((intent, vec))

    def _cosine_similarity(self, vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        if not vec_a or not vec_b:
            return 0.0
        dot = sum(val * vec_b.get(tok, 0.0) for tok, val in vec_a.items())
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    def _detect_intent(self, question: str) -> tuple[str, float]:
        q_lower = question.lower().strip()

        for merchant in KNOWN_MERCHANTS:
            if merchant in q_lower and not any(w in q_lower for w in ["subscription", "recurring", "save", "cut"]):
                return "merchant_search", 0.95

        for cat, keywords in CATEGORY_KEYWORDS.items():
            if any(re.search(rf"\b{kw}\b", q_lower) for kw in keywords):
                if not any(w in q_lower for w in ["subscription", "recurring", "anomaly", "unusual"]):
                    return "category_spend", 0.92

        tf = Counter(_tokenize(q_lower))
        q_vec = {tok: count * self.idf.get(tok, 1.0) for tok, count in tf.items()}

        best_intent = "top_categories"
        best_score = 0.0
        for intent, doc_vec in self.docs:
            score = self._cosine_similarity(q_vec, doc_vec)
            if score > best_score:
                best_score = score
                best_intent = intent

        if best_score < 0.18:
            return "top_categories", best_score
        return best_intent, round(best_score, 3)

    def _extract_category(self, question: str) -> str | None:
        q_lower = question.lower()
        for category, keywords in CATEGORY_KEYWORDS.items():
            if any(re.search(rf"\b{kw}\b", q_lower) for kw in keywords):
                return category
        return None

    def _extract_merchant(self, question: str) -> str | None:
        q_lower = question.lower()
        for merchant in KNOWN_MERCHANTS:
            if merchant in q_lower:
                return merchant.upper()
        match = re.search(r"\b(?:on|at|for)\s+([a-zA-Z]{3,15})\b", q_lower)
        if match:
            word = match.group(1)
            if word not in {"food", "month", "total", "money", "expenses", "bills", "shopping"}:
                return word.upper()
        return None

    def answer_question(self, question: str, db: sqlite3.Connection) -> dict:
        intent, _ = self._detect_intent(question)

        if intent == "merchant_search":
            merchant = self._extract_merchant(question) or "SWIGGY"
            sql = (
                "SELECT COUNT(*) AS txn_count, ROUND(SUM(amount), 2) AS total_spent, "
                "ROUND(AVG(amount), 2) AS avg_order "
                f"FROM transactions WHERE UPPER(description) LIKE '%{merchant}%';"
            )
            row = db.execute(sql).fetchone()
            if not row or not row["txn_count"]:
                return {
                    "answer": f"I couldn't find any transactions matching '{merchant}' in your statement.",
                    "sql_used": sql,
                    "data": [],
                }
            return {
                "answer": (
                    f"You made **{row['txn_count']} transactions** at **{merchant}** totaling "
                    f"**₹{row['total_spent']:,.2f}** (average ₹{row['avg_order']:,.2f} per order)."
                ),
                "sql_used": sql,
                "data": [dict(row)],
            }

        if intent == "category_spend":
            category = self._extract_category(question) or "Food & Dining"
            sql = (
                "SELECT category, COUNT(*) AS txn_count, ROUND(SUM(amount), 2) AS total_spent "
                f"FROM transactions WHERE category = '{category}' GROUP BY category;"
            )
            row = db.execute(sql).fetchone()
            if not row:
                return {
                    "answer": f"You have ₹0.00 recorded under **{category}**.",
                    "sql_used": sql,
                    "data": [],
                }
            return {
                "answer": (
                    f"You spent **₹{row['total_spent']:,.2f}** across **{row['txn_count']} transactions** "
                    f"in **{row['category']}**."
                ),
                "sql_used": sql,
                "data": [dict(row)],
            }

        if intent == "anomalies":
            sql = (
                "SELECT date, description, ROUND(amount, 2) AS amount, category "
                "FROM transactions WHERE is_anomaly = 1 ORDER BY amount DESC LIMIT 5;"
            )
            rows = [dict(r) for r in db.execute(sql).fetchall()]
            if not rows:
                return {
                    "answer": "Good news—no unusual spending spikes were flagged by the outlier detector.",
                    "sql_used": sql,
                    "data": [],
                }
            top = rows[0]
            return {
                "answer": (
                    f"I flagged **{len(rows)} unusual spending spike(s)**. The largest outlier was "
                    f"**₹{top['amount']:,.2f}** at `{top['description']}` on {top['date']}."
                ),
                "sql_used": sql,
                "data": rows,
            }

        if intent == "subscriptions":
            sql = (
                "SELECT description, ROUND(AVG(amount), 2) AS monthly_cost, COUNT(*) AS billing_cycles "
                "FROM transactions WHERE is_recurring = 1 GROUP BY description ORDER BY monthly_cost DESC;"
            )
            rows = [dict(r) for r in db.execute(sql).fetchall()]
            if not rows:
                return {
                    "answer": "No recurring monthly subscriptions were detected in this dataset.",
                    "sql_used": sql,
                    "data": [],
                }
            monthly_total = sum(r["monthly_cost"] for r in rows)
            names = ", ".join(r["description"].split("/")[-2] if "/" in r["description"] else r["description"] for r in rows[:3])
            return {
                "answer": (
                    f"You have **{len(rows)} recurring bills** costing approximately **₹{monthly_total:,.2f}/month** "
                    f"(including {names})."
                ),
                "sql_used": sql,
                "data": rows,
            }

        if intent == "biggest_expense":
            sql = (
                "SELECT date, description, category, ROUND(amount, 2) AS amount "
                "FROM transactions ORDER BY amount DESC LIMIT 5;"
            )
            rows = [dict(r) for r in db.execute(sql).fetchall()]
            if not rows:
                return {"answer": "No transactions found.", "sql_used": sql, "data": []}
            top = rows[0]
            return {
                "answer": (
                    f"Your single highest expense was **₹{top['amount']:,.2f}** ({top['category']}) "
                    f"for `{top['description']}` on {top['date']}."
                ),
                "sql_used": sql,
                "data": rows,
            }

        if intent == "monthly_trend":
            sql = (
                "SELECT strftime('%Y-%m', date) AS month, ROUND(SUM(amount), 2) AS total_spent, "
                "COUNT(*) AS txns FROM transactions GROUP BY month ORDER BY month ASC;"
            )
            rows = [dict(r) for r in db.execute(sql).fetchall()]
            if not rows:
                return {"answer": "No monthly trend data available.", "sql_used": sql, "data": []}
            peak = max(rows, key=lambda x: x["total_spent"])
            return {
                "answer": (
                    f"Across **{len(rows)} months**, your highest spending month was **{peak['month']}** "
                    f"at **₹{peak['total_spent']:,.2f}** ({peak['txns']} transactions)."
                ),
                "sql_used": sql,
                "data": rows,
            }

        if intent == "saving_tips":
            sql = (
                "SELECT category, ROUND(SUM(amount), 2) AS total_spent, COUNT(*) AS txns "
                "FROM transactions GROUP BY category ORDER BY total_spent DESC LIMIT 3;"
            )
            rows = [dict(r) for r in db.execute(sql).fetchall()]
            if not rows:
                return {"answer": "No transactions available for budget tips.", "sql_used": sql, "data": []}
            top = rows[0]
            potential_save = round(top["total_spent"] * 0.15, 2)
            return {
                "answer": (
                    f"Your biggest controllable category is **{top['category']}** (**₹{top['total_spent']:,.2f}** "
                    f"across {top['txns']} transactions). Trimming just 15% here would save you **₹{potential_save:,.2f}**."
                ),
                "sql_used": sql,
                "data": rows,
            }

        if intent == "total_spend":
            sql = "SELECT ROUND(SUM(amount), 2) AS total_spent, COUNT(*) AS total_txns FROM transactions;"
            row = db.execute(sql).fetchone()
            return {
                "answer": (
                    f"Your total recorded expenditure is **₹{row['total_spent']:,.2f}** "
                    f"across **{row['total_txns']} transactions**."
                ),
                "sql_used": sql,
                "data": [dict(row)],
            }

        sql = (
            "SELECT category, ROUND(SUM(amount), 2) AS total_spent, COUNT(*) AS txns "
            "FROM transactions GROUP BY category ORDER BY total_spent DESC LIMIT 5;"
        )
        rows = [dict(r) for r in db.execute(sql).fetchall()]
        summary = ", ".join(f"**{r['category']}** (₹{r['total_spent']:,.0f})" for r in rows[:3])
        return {
            "answer": f"Your top 3 spending categories are {summary}.",
            "sql_used": sql,
            "data": rows,
        }


_copilot = LocalFinancialCopilot()


def ask_financial_copilot(question: str, db: sqlite3.Connection) -> dict:
    return _copilot.answer_question(question, db)