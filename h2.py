import re
import sqlglot
from sqlglot import exp
from sqlalchemy import create_engine, text

# ===============================
# RESULT CLASS
# ===============================
class ValidationResult:
    def __init__(self, passed, layer, check, message):
        self.passed = passed
        self.layer = layer
        self.check = check
        self.message = message


# ===============================
# PROMPT GUARD
# ===============================
class PromptGuard:
    def build_prompt(self, question, schema):
        return f"""
You are a strict SQL generator.

RULES:
- Use ONLY provided schema
- DO NOT hallucinate tables/columns
- ONLY SELECT queries allowed
- If unsure return: INSUFFICIENT_SCHEMA

Schema:
{schema}

Question:
{question}

Return only SQL.
"""


# ===============================
# OUTPUT PARSER
# ===============================
class OutputParser:
    def parse(self, response):
        if "INSUFFICIENT_SCHEMA" in response:
            raise ValueError("LLM could not answer safely")

        if "SELECT" not in response.upper():
            raise ValueError("Invalid SQL output")

        return response.strip()


# ===============================
# SQL CLEANER
# ===============================
class SQLCleaner:
    def clean(self, sql):
        sql = sql.strip()
        sql = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
        sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)
        sql = " ".join(sql.split())
        return sql.rstrip(";").strip()


# ===============================
# STATIC VALIDATOR (FIXED)
# ===============================
class StaticValidator:
    def validate(self, sql):
        try:
            ast = sqlglot.parse_one(sql)
        except Exception as e:
            return [ValidationResult(False, "static", "syntax", str(e))]

        if not isinstance(ast, (exp.Select, exp.Union, exp.With, exp.Intersect, exp.Except)):
            return [ValidationResult(False, "static", "read_only", "Only SELECT-type queries allowed")]

        return [ValidationResult(True, "static", "ok", "OK")]


# ===============================
# SCHEMA VALIDATOR (FULL VERSION)
# ===============================
class SchemaValidator:
    def __init__(self, schema):
        self.schema = {t.lower(): set(cols) for t, cols in schema.items()}

    def validate(self, sql):
        try:
            ast = sqlglot.parse_one(sql)
        except Exception as e:
            return [ValidationResult(False, "schema", "syntax", str(e))]

        for table in ast.find_all(exp.Table):
            if table.name.lower() not in self.schema:
                return [ValidationResult(False, "schema", "table", f"Unknown table {table.name}")]

        for col in ast.find_all(exp.Column):
            if col.table and col.table.lower() in self.schema:
                if col.name.lower() not in self.schema[col.table.lower()]:
                    return [ValidationResult(False, "schema", "column", f"Unknown column {col.name}")]

        return [ValidationResult(True, "schema", "ok", "OK")]


# ===============================
# LOGICAL VALIDATOR
# ===============================
class LogicalValidator:
    def validate(self, question, sql):
        q = question.lower()
        s = sql.lower()

        errors = []

        if "top 5" in q and "limit 5" not in s:
            errors.append("Missing LIMIT 5")

        if "how many" in q and "count(" not in s:
            errors.append("Missing COUNT()")

        if "highest" in q and ("order by" not in s or "desc" not in s):
            errors.append("Missing ORDER BY DESC")

        if errors:
            return [ValidationResult(False, "logic", "semantic", "; ".join(errors))]

        return [ValidationResult(True, "logic", "ok", "OK")]


# ===============================
# PARAM VALIDATOR (NEW)
# ===============================
class ParamValidator:
    def validate(self, sql, params):
        placeholders = re.findall(r"\$\d+", sql)
        if len(placeholders) != len(params):
            return [ValidationResult(
                False, "param", "count",
                f"Expected {len(placeholders)} params, got {len(params)}"
            )]
        return [ValidationResult(True, "param", "ok", "OK")]


# ===============================
# RBAC VALIDATOR
# ===============================
class RBACValidator:
    def __init__(self, permissions):
        self.permissions = permissions

    def validate(self, sql, role):
        if role not in self.permissions:
            return [ValidationResult(False, "rbac", "role", "Invalid role")]

        return [ValidationResult(True, "rbac", "ok", "OK")]


# ===============================
# SELF CHECK
# ===============================
class SelfCheck:
    def __init__(self, llm):
        self.llm = llm

    def validate(self, question, sql):
        prompt = f"""
Check if SQL correctly answers question.

Q: {question}
SQL: {sql}

Answer YES or NO.
"""
        result = self.llm(prompt)
        return "YES" in result.upper()


# ===============================
# VALIDATION PIPELINE
# ===============================
class ValidationPipeline:
    def __init__(self, schema, permissions):
        self.cleaner = SQLCleaner()
        self.static = StaticValidator()
        self.schema = SchemaValidator(schema)
        self.logic = LogicalValidator()
        self.param = ParamValidator()
        self.rbac = RBACValidator(permissions)

    def validate(self, question, sql, role, params=None):
        sql = self.cleaner.clean(sql)
        params = params or []

        checks = []

        for validator in [self.static, self.schema]:
            res = validator.validate(sql)
            checks.extend(res)
            if not all(r.passed for r in res):
                return False, sql, checks

        logic_res = self.logic.validate(question, sql)
        checks.extend(logic_res)
        if not all(r.passed for r in logic_res):
            return False, sql, checks

        param_res = self.param.validate(sql, params)
        checks.extend(param_res)
        if not all(r.passed for r in param_res):
            return False, sql, checks

        rbac_res = self.rbac.validate(sql, role)
        checks.extend(rbac_res)

        return all(r.passed for r in checks), sql, checks


# ===============================
# SAFE EXECUTOR
# ===============================
class SafeExecutor:
    def __init__(self, db_url):
        self.engine = create_engine(db_url)

    def execute(self, sql):
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(sql))
                return result.fetchall()
        except Exception as e:
            return str(e)


# ===============================
# MAIN GUARDED SYSTEM
# ===============================
class GuardedSQLSystem:
    def __init__(self, llm, schema, permissions, db_url):
        self.llm = llm
        self.prompt_guard = PromptGuard()
        self.parser = OutputParser()
        self.validator = ValidationPipeline(schema, permissions)
        self.self_check = SelfCheck(llm)
        self.executor = SafeExecutor(db_url)

    def run(self, question, role, params=None, max_retries=2):
        prompt = self.prompt_guard.build_prompt(question, schema)

        for attempt in range(max_retries + 1):

            raw_sql = self.llm(prompt)

            try:
                sql = self.parser.parse(raw_sql)
            except Exception as e:
                return {"error": str(e)}

            passed, clean_sql, checks = self.validator.validate(question, sql, role, params)

            if passed:
                if self.self_check.validate(question, clean_sql):
                    result = self.executor.execute(clean_sql)
                    return {"sql": clean_sql, "result": result}

            # Retry with hint
            errors = [c.message for c in checks if not c.passed]
            hint = "Fix SQL errors"

            if any("Unknown table" in e for e in errors):
                hint = "Use only valid tables"
            elif any("Unknown column" in e for e in errors):
                hint = "Use correct columns"
            elif any("LIMIT" in e for e in errors):
                hint = "Add proper LIMIT"

            prompt += f"\nFix errors: {errors}\nHint: {hint}"

        return {"error": errors}