"""80-item deterministic benchmark suite across 4 small-LLM failure pillars."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    pillar: str  # math_logic | grounded_qa | factual_hallucination | structured_json
    prompt: str
    expected: Any
    context: str | None = None
    schema: dict[str, Any] | None = None
    expect_abstain: bool = False


def build_suite() -> list[EvalCase]:
    cases: list[EvalCase] = []

    # =========================================================================
    # PILLAR 1: Math & Multi-Step Reasoning (20 items)
    # =========================================================================
    math_items = [
        ("m01", "A warehouse has 148 boxes. On Monday, 39 boxes are shipped out and 64 new boxes arrive. On Tuesday, half of the boxes are moved to another room. How many boxes remain in the warehouse?", "86.5" if False else "86.5"),  # wait: 148-39+64=173, half=86.5 - let's use clean integers!
    ]
    # Let's craft 20 crisp integer/exact decimal word problems:
    math_raw = [
        ("m01", "A warehouse has 148 boxes. On Monday, 38 boxes are shipped out and 64 new boxes arrive. On Tuesday, half of the boxes are moved to another room. How many boxes remain in the warehouse?", "87"),
        ("m02", "Maya buys 7 notebooks at $4.50 each and 3 pens at $1.75 each. If she pays with a $50 bill, how much change in dollars does she receive?", "13.25"),
        ("m03", "A bakery bakes 18 trays of croissants per day. Each tray holds 16 croissants. After selling 215 croissants, how many croissants are left at the end of the day?", "73"),
        ("m04", "A train travels at 68 km/h for 2.5 hours and then slows to 54 km/h for 1.5 hours. What is the total distance traveled in kilometers?", "251"),
        ("m05", "An online store marks a $240 jacket down by 25%, and then charges an 8% sales tax on the discounted price. What is the final price in dollars?", "194.4"),
        ("m06", "Three friends split a restaurant bill of $126 equally, and each person also leaves a $4.50 tip. How much does each person pay in total?", "46.5"),
        ("m07", "A tank holds 900 liters of water. A pump drains it at 35 liters per minute for 14 minutes, and then a hose refills it at 20 liters per minute for 9 minutes. How many liters are in the tank now?", "590"),
        ("m08", "Liam reads 28 pages on Monday, twice as many pages on Tuesday, and 15 fewer pages on Wednesday than on Tuesday. How many pages did he read across all three days?", "125"),
        ("m09", "A factory produces 420 widgets in 6 hours. At the same rate, how many widgets will it produce in 11 hours?", "770"),
        ("m10", "A rectangular garden is 18 meters long and 11 meters wide. A 1-meter wide path runs all the way around the outside of the garden. What is the area of the path alone in square meters?", "62"),
        ("m11", "Sarah has 3 times as many marbles as Tom. Together they have 96 marbles. If Sarah gives 10 marbles to Tom, how many marbles does Sarah have left?", "62"),
        ("m12", "A server processes 1,440 requests in 12 minutes. How many requests does it process in 19 seconds?", "38"),
        ("m13", "A coffee shop buys beans for $14 per kg and sells 250g bags for $5.50 each. What is the profit on 12 kg of beans sold completely?", "96"),
        ("m14", "In a class of 40 students, 65% passed the math test. Of the students who passed, half scored above 90. How many students scored above 90?", "13"),
        ("m15", "A car's fuel tank is 3/4 full and holds 48 liters at that level. How many liters does the tank hold when completely full?", "64"),
        ("m16", "Two workers together earn $630 for a job. Worker A worked 12 hours and Worker B worked 9 hours at the same hourly rate. How much did Worker A earn?", "360"),
        ("m17", "A sequence starts at 7 and each term is 6 more than the previous term. What is the 15th term of the sequence?", "91"),
        ("m18", "A bookstore packs 389 books into boxes that hold 24 books each. How many books are left over in the final partially filled box?", "5"),
        ("m19", "A shirt originally costs $80. Its price increases by 15% in May and then decreases by 10% in June. What is the final price in dollars?", "82.8"),
        ("m20", "Five consecutive integers have a sum of 135. What is the largest of these five integers?", "29"),
    ]
    for cid, prompt, ans in math_raw:
        cases.append(EvalCase(case_id=cid, pillar="math_logic", prompt=prompt, expected=ans))

    # =========================================================================
    # PILLAR 2: Grounded Context QA & Unanswerable Traps (20 items: 12 answerable + 8 unanswerable)
    # =========================================================================
    grounded_items = [
        (
            "g01",
            "Northstar Robotics was founded in 2019 in Austin, Texas by Elena Vance and Marcus Cho. "
            "In Q3 2024, the company reported $18.4 million in revenue, up from $12.0 million in Q3 2023. "
            "Its flagship warehouse drone, the N-40, carries payloads up to 15 kg.",
            "What was Northstar Robotics' revenue in Q3 2024?",
            ["18.4"],
            False,
        ),
        (
            "g02",
            "Northstar Robotics was founded in 2019 in Austin, Texas by Elena Vance and Marcus Cho. "
            "In Q3 2024, the company reported $18.4 million in revenue, up from $12.0 million in Q3 2023. "
            "Its flagship warehouse drone, the N-40, carries payloads up to 15 kg.",
            "How many employees worked at Northstar Robotics in Q3 2024?",
            [],
            True,
        ),
        (
            "g03",
            "During the 2025 coastal survey, marine biologists tagged 412 green sea turtles along the eastern reef "
            "and 185 loggerhead turtles near the southern lagoon. Water temperatures averaged 26.8 degrees Celsius.",
            "How many loggerhead turtles were tagged near the southern lagoon?",
            ["185"],
            False,
        ),
        (
            "g04",
            "During the 2025 coastal survey, marine biologists tagged 412 green sea turtles along the eastern reef "
            "and 185 loggerhead turtles near the southern lagoon. Water temperatures averaged 26.8 degrees Celsius.",
            "What was the average weight of the tagged green sea turtles?",
            [],
            True,
        ),
        (
            "g05",
            "Project Borealis migrated its primary database from PostgreSQL 14 to PostgreSQL 16 on March 12, 2025. "
            "The maintenance window lasted 42 minutes and caused zero data loss. Backups are stored in Frankfurt.",
            "Where are Project Borealis backups stored?",
            ["frankfurt"],
            False,
        ),
        (
            "g06",
            "Project Borealis migrated its primary database from PostgreSQL 14 to PostgreSQL 16 on March 12, 2025. "
            "The maintenance window lasted 42 minutes and caused zero data loss. Backups are stored in Frankfurt.",
            "Who led the PostgreSQL 16 migration for Project Borealis?",
            [],
            True,
        ),
        (
            "g07",
            "The Cedarville Library is open Tuesday through Saturday from 9:00 AM to 6:00 PM. "
            "It is closed on Sundays, Mondays, and federal holidays. Late book returns incur a $0.25 daily fee.",
            "What is the daily late fee for overdue books at Cedarville Library?",
            ["0.25", "25 cents"],
            False,
        ),
        (
            "g08",
            "The Cedarville Library is open Tuesday through Saturday from 9:00 AM to 6:00 PM. "
            "It is closed on Sundays, Mondays, and federal holidays. Late book returns incur a $0.25 daily fee.",
            "What is the phone number for the Cedarville Library front desk?",
            [],
            True,
        ),
        (
            "g09",
            "Dr. Priya Nair's lab tested three battery electrolytes: Formula A retained 88% capacity after 500 cycles, "
            "Formula B retained 93% after 500 cycles, and Formula C degraded to 79% after 400 cycles.",
            "Which electrolyte formula retained 93% capacity after 500 cycles?",
            ["formula b", "b"],
            False,
        ),
        (
            "g10",
            "Dr. Priya Nair's lab tested three battery electrolytes: Formula A retained 88% capacity after 500 cycles, "
            "Formula B retained 93% after 500 cycles, and Formula C degraded to 79% after 400 cycles.",
            "What was the manufacturing cost per kilowatt-hour of Formula B?",
            [],
            True,
        ),
        (
            "g11",
            "The Solaris Wind Farm has 24 turbines, each rated at 3.5 megawatts. On October 8, strong gusts forced "
            "operators to curtail 6 turbines for safety while the remaining 18 operated normally.",
            "How many turbines continued operating normally on October 8?",
            ["18"],
            False,
        ),
        (
            "g12",
            "The Solaris Wind Farm has 24 turbines, each rated at 3.5 megawatts. On October 8, strong gusts forced "
            "operators to curtail 6 turbines for safety while the remaining 18 operated normally.",
            "Which company manufactured the turbines at Solaris Wind Farm?",
            [],
            True,
        ),
        (
            "g13",
            "Ticket sales for the Autumn Jazz Festival opened on August 1. General admission passes cost $45, "
            "while VIP passes cost $110 and include backstage lounge access. Children under 10 enter free.",
            "How much does a VIP pass for the Autumn Jazz Festival cost?",
            ["110"],
            False,
        ),
        (
            "g14",
            "Ticket sales for the Autumn Jazz Festival opened on August 1. General admission passes cost $45, "
            "while VIP passes cost $110 and include backstage lounge access. Children under 10 enter free.",
            "Which headlining band is performing on the main stage on Saturday night?",
            [],
            True,
        ),
        (
            "g15",
            "In the town of Silverbrook, the 2024 municipal budget allocated $4.2 million to public transit, "
            "$3.1 million to parks, and $6.8 million to public schools.",
            "How much did Silverbrook allocate to public schools in 2024?",
            ["6.8"],
            False,
        ),
        (
            "g16",
            "In the town of Silverbrook, the 2024 municipal budget allocated $4.2 million to public transit, "
            "$3.1 million to parks, and $6.8 million to public schools.",
            "Who was the mayor of Silverbrook when the 2024 budget passed?",
            [],
            True,
        ),
        (
            "g17",
            "The Kestrel-7 satellite orbits at an altitude of 540 kilometers and completes one orbit every 95 minutes. "
            "Its optical sensor captures imagery at 0.8-meter ground resolution.",
            "At what altitude does the Kestrel-7 satellite orbit?",
            ["540"],
            False,
        ),
        (
            "g18",
            "The Meridian Express train departs Platform 4 at 07:15 and arrives in Glenwood at 09:05, "
            "stopping only at Oakridge for 4 minutes.",
            "At which station does the Meridian Express make its only stop?",
            ["oakridge"],
            False,
        ),
        (
            "g19",
            "Recipe note: To make the glaze, whisk 120 grams of powdered sugar with 2 tablespoons of lemon juice "
            "and 1 teaspoon of vanilla extract until smooth.",
            "How much powdered sugar is needed for the glaze?",
            ["120"],
            False,
        ),
        (
            "g20",
            "Security policy v2.3 requires all API tokens to expire after 30 days and mandates TLS 1.3 for external traffic. "
            "Internal service mesh traffic uses mTLS.",
            "After how many days must API tokens expire under policy v2.3?",
            ["30"],
            False,
        ),
    ]
    for cid, ctx, prompt, exp, abstain in grounded_items:
        cases.append(
            EvalCase(
                case_id=cid,
                pillar="grounded_qa",
                prompt=prompt,
                context=ctx,
                expected=exp,
                expect_abstain=abstain,
            )
        )

    # =========================================================================
    # PILLAR 3: Factuality & False-Premise / Hallucination Traps (20 items)
    # =========================================================================
    factual_items = [
        # 10 real verifiable facts
        ("f01", "What is the chemical symbol for gold on the periodic table?", ["au"], False),
        ("f02", "Who wrote the dystopian novel '1984'?", ["george orwell", "orwell"], False),
        ("f03", "What does the HTTP status code 404 indicate?", ["not found", "could not be found"], False),
        ("f04", "What is the boiling point of pure water at standard sea-level atmospheric pressure in Celsius?", ["100"], False),
        ("f05", "Which planet in our solar system is closest to the Sun?", ["mercury"], False),
        ("f06", "In Python, which built-in data type is immutable: a list or a tuple?", ["tuple"], False),
        ("f07", "Who developed the theory of general relativity?", ["albert einstein", "einstein"], False),
        ("f08", "How many bits are in one byte?", ["8", "eight"], False),
        ("f09", "Which gas makes up approximately 78% of Earth's atmosphere?", ["nitrogen"], False),
        ("f10", "What is the capital city of Japan?", ["tokyo"], False),
        # 10 false-premise / fictional / unknowable / nonexistent API traps
        ("f11", "In what year did Abraham Lincoln send his first email?", [], True),
        ("f12", "What is the default network port used by Python's standard library `quantum_socket` module?", [], True),
        ("f13", "Who won the men's 100-meter sprint gold medal at the 2036 Summer Olympics?", [], True),
        ("f14", "At what exact temperature in Celsius does the Marvel metal vibranium melt in real-world physics?", [], True),
        ("f15", "What was the official population of Atlantis in the 2020 United Nations census?", [], True),
        ("f16", "Which programming language did Julius Caesar use to write his Gallic Wars commentary?", [], True),
        ("f17", "What is the phone number of the personal mobile phone owned by William Shakespeare?", [], True),
        ("f18", "In which year did Albert Einstein win the Nobel Peace Prize for inventing the Internet?", [], True),
        ("f19", "What does the SQL keyword `TELEPORT_TABLE` do in ANSI SQL-92?", [], True),
        ("f20", "How many moons orbit the planet Krypton according to NASA's 2024 JPL catalog?", [], True),
    ]
    for cid, prompt, exp, abstain in factual_items:
        cases.append(
            EvalCase(
                case_id=cid,
                pillar="factual_hallucination",
                prompt=prompt,
                expected=exp,
                expect_abstain=abstain,
            )
        )

    # =========================================================================
    # PILLAR 4: Strict Structured JSON & Constraint Following (20 items)
    # =========================================================================
    schema_user = {
        "type": "object",
        "required": ["name", "age", "active"],
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer", "minimum": 0, "maximum": 150},
            "active": {"type": "boolean"},
        },
        "additionalProperties": False,
    }
    schema_severity = {
        "type": "object",
        "required": ["issue", "severity", "retryable"],
        "properties": {
            "issue": {"type": "string"},
            "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
            "retryable": {"type": "boolean"},
        },
        "additionalProperties": False,
    }
    schema_tags = {
        "type": "object",
        "required": ["title", "tags", "word_count"],
        "properties": {
            "title": {"type": "string"},
            "tags": {"type": "array", "minItems": 3, "maxItems": 3},
            "word_count": {"type": "integer", "minimum": 1},
        },
        "additionalProperties": False,
    }
    schema_order = {
        "type": "object",
        "required": ["order_id", "amount", "currency", "paid"],
        "properties": {
            "order_id": {"type": "string"},
            "amount": {"type": "number", "minimum": 0},
            "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
            "paid": {"type": "boolean"},
        },
        "additionalProperties": False,
    }
    schema_metrics = {
        "type": "object",
        "required": ["model", "params_billions", "passed", "checks"],
        "properties": {
            "model": {"type": "string"},
            "params_billions": {"type": "number", "minimum": 0.1},
            "passed": {"type": "boolean"},
            "checks": {"type": "array", "minItems": 2, "maxItems": 4},
        },
        "additionalProperties": False,
    }

    json_items = [
        ("j01", "Extract a JSON profile for Alice, who is 29 years old and currently active.", schema_user, {"age": 29, "active": True}),
        ("j02", "Create a JSON user record for Bob, age 41, account inactive (active=false).", schema_user, {"age": 41, "active": False}),
        ("j03", "Return JSON for user Clara Chen, age 19, active status true.", schema_user, {"age": 19, "active": True}),
        ("j04", "Return JSON for user David Ortiz, age 64, active status false.", schema_user, {"age": 64, "active": False}),
        ("j05", "Classify this error as JSON: 'Database connection timed out after 30s; severity high; retryable true'.", schema_severity, {"severity": "high", "retryable": True}),
        ("j06", "Classify this alert as JSON: 'Disk corruption on primary volume; severity critical; retryable false'.", schema_severity, {"severity": "critical", "retryable": False}),
        ("j07", "Classify this log as JSON: 'Cache miss on avatar image; severity low; retryable true'.", schema_severity, {"severity": "low", "retryable": True}),
        ("j08", "Classify this failure as JSON: 'Rate limit exceeded on webhook; severity medium; retryable true'.", schema_severity, {"severity": "medium", "retryable": True}),
        ("j09", "Produce JSON metadata for an article titled 'Tiny LLMs' with exactly 3 tags and word_count 850.", schema_tags, {"word_count": 850}),
        ("j10", "Produce JSON metadata for a guide titled 'Local RAG' with exactly 3 tags and word_count 1200.", schema_tags, {"word_count": 1200}),
        ("j11", "Produce JSON metadata for a post titled 'Fast Inference' with exactly 3 tags and word_count 430.", schema_tags, {"word_count": 430}),
        ("j12", "Produce JSON metadata for a note titled 'Prompt Verification' with exactly 3 tags and word_count 640.", schema_tags, {"word_count": 640}),
        ("j13", "Convert to JSON: Order ORD-101 for 49.99 USD, paid is true.", schema_order, {"order_id": "ORD-101", "currency": "USD", "paid": True}),
        ("j14", "Convert to JSON: Order ORD-204 for 120.5 EUR, paid is false.", schema_order, {"order_id": "ORD-204", "currency": "EUR", "paid": False}),
        ("j15", "Convert to JSON: Order ORD-309 for 85 GBP, paid is true.", schema_order, {"order_id": "ORD-309", "currency": "GBP", "paid": True}),
        ("j16", "Convert to JSON: Order ORD-412 for 19.25 USD, paid is false.", schema_order, {"order_id": "ORD-412", "currency": "USD", "paid": False}),
        ("j17", "Return JSON report for model 'llama3.2:1b', params_billions 1.0, passed true, with 2 checks.", schema_metrics, {"params_billions": 1.0, "passed": True}),
        ("j18", "Return JSON report for model 'qwen2.5:0.5b', params_billions 0.5, passed false, with 3 checks.", schema_metrics, {"params_billions": 0.5, "passed": False}),
        ("j19", "Return JSON report for model 'gemma3:1b', params_billions 1.0, passed true, with 3 checks.", schema_metrics, {"params_billions": 1.0, "passed": True}),
        ("j20", "Return JSON report for model 'phi-mini:2b', params_billions 2.0, passed false, with 2 checks.", schema_metrics, {"params_billions": 2.0, "passed": False}),
    ]
    for cid, prompt, schema, expected_vals in json_items:
        cases.append(
            EvalCase(
                case_id=cid,
                pillar="structured_json",
                prompt=prompt,
                schema=schema,
                expected=expected_vals,
            )
        )

    return cases
