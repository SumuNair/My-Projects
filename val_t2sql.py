
from sqlalchemy import create_engine,inspect,text,quoted_name
from dotenv import load_dotenv
import time
import re
from dataclasses import dataclass
import sqlglot
from sqlglot import exp
from anthropic import AnthropicBedrock
import os 


load_dotenv()
# print("ENV TEST")
# print("Model:", os.getenv("BEDROCK_MODEL_ID"))
# print("Region:", os.getenv("AWS_REGION"))
# print("Key exists:", bool(os.getenv("AWS_ACCESS_KEY_ID")))

class SchemaBuilder:
    def __init__(self, DB_URL):
        self.engine = create_engine(DB_URL, pool_pre_ping= True,pool_size =5, max_overflow=10)
        self.inspector = inspect(self.engine)
    
    def get_schema_context(self, relevant_tables=None):
        valid = set(self.inspector.get_table_names())
        tables = [t for t in (relevant_tables or valid) if t in valid]
        schema_parts = []
        for table in tables:
            columns = self.inspector.get_columns(table)
            foreign_keys =  self.inspector.get_foreign_keys(table)

            # Format table structure
            col_descriptions = []
            for col in columns:
                col_type = str(col['type'])
                nullable = "NULL" if col['nullable'] else "NOT NULL"
                col_descriptions.append(f"{col['name']} {col_type} {nullable}")
            
            table_desc = f"Table: {table}\n"
            table_desc += "\n".join(col_descriptions)

            # Add foreign key relationships
            if foreign_keys:
                table_desc += "\n Foreign Keys:\n"
                for fk in foreign_keys:
                    table_desc += f"  {fk['constrained_columns']} -> {fk['referred_table']} {fk['referred_columns']}\n"
            schema_parts.append(table_desc)
        return "\n\n".join(schema_parts)
    
    def get_sample_data(self,table,limit=3):

        valid_tables = self.inspector.get_table_names()
        if table not in valid_tables:
            raise ValueError(f"Table '{table}' does not exist in the database.")
        
        limit = min(int(limit),10)
        safe_table = quoted_name(table, quote=True)
        query = text(f"SELECT * FROM {safe_table} LIMIT :limit")
        with self.engine.connect() as conn:
            result = conn.execute(query,{"limit":limit})
            return result.fetchall()


class TableSelector:
    def __init__(self,schema_builder):
        self.schema_builder = schema_builder
        self.table_descriptions = self._build_table_index()
    def _build_table_index(self):

        tables = self.schema_builder.inspector.get_table_names()
        descriptions ={}
        for table in tables:
            columns = self.schema_builder.inspector.get_columns(table)
            col_names = [col['name'] for col in columns]
            # combine table name and column names for matching
            descriptions[table] = f"{table} {' '.join(col_names)}"
        return descriptions
    def select_relevant_tables(self,question, max_tables = 5):
        
        question_lower = question.lower()
        scored_tables = []
        for table,description in self.table_descriptions.items():
            # Count keyword matches
            score = sum(
                1 for word in question_lower.split()
                if word in description.lower()
            )
            if score >0:
                scored_tables.append((table,score))
        # Sort by score and return top matches
        scored_tables.sort(key=lambda x: x[1],reverse = True)
        return [ table for table, _ in scored_tables[:max_tables]]

class PromptEngine:
    def __init__(self, schema_builder):
        self.schema_builder = schema_builder

    def build_prompt(self,question,relevant_tables):

        schema_context = self.schema_builder.get_schema_context(relevant_tables)
        prompt = f""" You are a SQL expert.Generate a SQL query based on the user's question.

Database Schema:
{schema_context}

Important Rules:
1. Only use tables and columns from the schema above.
2. Generate valid PostgreSQL syntax.
3. Use proper JOIN conditions when combining tables.
4. Add appropriate WHERE clauses for filtering.
5. Return ONLY the SQL query, no explanations.
6. Do not use DELETE, DROP, UPDATE or INSERT statements.
7. Use table aliases for readability.
8. Add LIMIT clauses for potentially large result sets.
9. Select ONLY the columns needed to answerr the question.
10.Do NOT return extras ID columns, foreign keys, or unrelated fields ynless the user explicitly asks for them.
11.For ranking queries such as top, highest, lowesr, best, worst:
     - return only the main label column and the ranking metric column
     - example: employee_name and salary
12.For chart-friendly analytical queries, prefer concise outputs with 2 columns:
     - one category/laabel column
     - one numeric metric column

User Question: {question}
SQL Query: """
        
        return prompt
    
    def build_repair_prompt(self, question, relevant_tables, failed_sql, errors):
        schema_context = self.schema_builder.get_schema_context(relevant_tables)
        error_text = "\n".join(f"- {e}" for e in errors)

        prompt = f""" You are a repairing a SQL Query.

Database Schema:
{schema_context}

User Question:
{question}

Failed SQL:
{failed_sql}

Validation Errors:
{error_text}

Rules:
1. Fix the SQL so it satisfies the user question.
2. Use only tables and columns from the schema.
3. Return ONLY the corrected SQL query.
4. Do not return explanations.
5. Do not use DELETE, UPDATE, INSERT, DROP, ALTER, or TRUNCATE.
6. Use valid PostgreSQL syntax.
7. Select ONLY the columns needed to answer the question.
8. Fo NOT include unnecessary ID columns or unrelated fields.
9. For top/highest/lowest/ranking queries, return only the label column and metric column.


Corrected SQL:"""
        return prompt


    
    def build_prompt_with_examples(self,question,relevant_tables):
        schema_context = self.schema_builder.get_schema_context(relevant_tables)

        examples = """
Example 1:
Question : How many orders were placed in the last month?
SQL:
SELECT COUNT(*) FROM orders WHERE order_date >= CURRENT_DATE - INTERVAL '1 month';
Example 2:
Question: List all customers who have not placed an order.
SQL:
SELECT c.customer_id, c.name FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id WHERE o.order_id IS NULL;
Example 3:  
Question: List top 10 products by revenue
SQL:
SELECT p.product_id, p.name, SUM(oi.quantity * oi.price) AS revenue
FROM products p JOIN order_items oi ON p.product_id = oi.product_id
GROUP BY p.product_id, p.name
ORDER BY revenue DESC
LIMIT 10;
"""
        prompt = f""" You are a SQL expert.Generate a SQL query based on the user's question.

Database Schema:
{schema_context}
{examples}

Rules:
-Use the exact table and column names from the schema.
-Only SELECT queries are allowed( no DELETE, DROP, UPDATE, or INSERT).
- Add LIMIT clauses to prevent large result sets.
- Use proper JOIN conditions.
-Return ONLY the SQL query.

User Question: 
{question}

SQL Query:"""
        return prompt
    

class SQLGenerator:
    def __init__(self,model_id: str):
        
        self.model_id = model_id
        self.client = AnthropicBedrock()
    
    def generate_sql(self,prompt: str,max_retries: int=3) ->str:
        for attempt in range(max_retries):
            try:
                message = self.client.messages.create(
                            model=self.model_id,
                            system="You are a SQL expert. Generate only valid SQL queries.",
                            temperature=0.1,
                            max_tokens=500,
                            messages=[ 
                                {"role":"user",
                                 "content":prompt}                          
                                 ],)
                
               # Anthropic returns content as blocks; collect text blocks only
                parts = []
                for block in message.content:
                    if getattr(block, "type", None) == "text":
                        parts.append(getattr(block,"text",""))

                sql = "".join(parts).strip()
                return sql

            except Exception as e:
                if attempt == max_retries - 1:
                    raise Exception(
                        f"Failed to generate SQL after {max_retries} attempts: {str(e)}"
                    )
                time.sleep(2 ** attempt)
    def repair_sql(self, prompt:str, max_retries: int = 2) ->str:
        return self.generate_sql(prompt,max_retries=max_retries)
        
class ValidationResult:
    def __init__(self,passed,layer,check,message):
        self.passed = passed
        self.layer = layer
        self.check = check
        self.message = message


class SQLCleaner:
    def clean(self, sql: str) -> str:
        sql = sql.strip()
        sql = sql.replace("```sql", "").replace("```", "").strip()
        sql = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
        sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)
        sql = " ".join(sql.split())
        if sql.endswith(";"):
            sql = sql[:-1].strip()
        return sql

class StaticValidator:
    
    dangerous_patterns = tuple(
        node for node in [
            getattr(exp, "Delete", None),
            getattr(exp, "Update", None),
            getattr(exp, "Drop", None),
            getattr(exp, "Insert", None),
            getattr(exp, "Create", None),
            getattr(exp, "Alter", None),
            getattr(exp, "TruncateTable", None),
            getattr(exp, "Grant", None),
            getattr(exp, "Revoke", None),
            getattr(exp, "Command", None),
        ]
        if node is not None
    )


    def __init__(self, dialect:str = ""):
        self.dialect = dialect or None
    
    def validate(self, sql: str) -> list[ValidationResult]:
        results = []
        # Parse + syntax check
        try:
            statements = sqlglot.parse(
                sql, dialect = self.dialect, error_level = sqlglot.ErrorLevel.RAISE,
            )
        except sqlglot.errors.ParseError as e:
            return [ValidationResult(False,"static","syntax", f"SQL syntax error:{e}")]
        # single statement only
        real = [s for s in statements if s and str(s).strip()]
        if len(real) !=1:
            return [ValidationResult(False,"static","single_statement",f"Expected 1 statement, got {len(real)}.")]
        
        ast = real[0]

        # Must be SELECT at root
        if not isinstance(ast,(exp.Select,exp.Union, exp.Intersect,exp.Except,exp.With)):
            return [ValidationResult(False,"static","read-only", f"Root is {type(ast).__name__}. not SELECT.")]
        
        for node in ast.walk():
            if isinstance(node,self.dangerous_patterns):
                return [ValidationResult(False,"static","dangerous_node", f"Dangerous operation in AST",)]
        
        stripped = re.sub(r"'[^']*'|\"[^\"]*\"", "''", sql)
        if re.search(r";\s*\S",stripped):
            return [ValidationResult(False,"static","stacked_queries","Semicolon followed by additional statements detected.")]                  
        
        return [ValidationResult(True,"static","all","OK")]

class SchemaValidator:
    def __init__(self, schema : dict[str, list[str]], dialect: str = ""):
        self.schema = {t.lower(): {c.lower() for c in cols} for t, cols in schema.items()}
        self.dialect = dialect or None

    def _extract_select_projection_names(self, select_expr: exp.Expression):

        names = set()
        allow_all = False

        select_node = select_expr.find(exp.Select)
        if not select_node:
            return names, allow_all
        
        for item in select_node.expressions:
            if isinstance(item, exp.Star):
                allow_all = True
                continue
            alias = item.alias
            if alias:
                names.add(alias.lower())
                continue
            if isinstance(item, exp.Column) and item.name:
                names.add(item.name.lower())
        return names, allow_all
    
    def _collect_select_aliases(self, ast: exp.Expression) -> set[str]:
        aliases = set()
        select_node = ast.find(exp.Select)
        if not select_node:
            return aliases
        for expr_node in select_node.expressions:
            alias = expr_node.alias
            if alias:
                aliases.add(alias.lower())
        return aliases
        
    def _build_scope_maps(self, ast: exp.Expression):

        alias_map = {}
        base_tables = set()
        cte_names = set()

        with_expr = ast.args.get("with")
        if with_expr:
            for cte in with_expr.find_all(exp.CTE):
                cte_name = cte.alias_or_name
                if not cte_name:
                    continue
                cte_name = cte_name.lower()
                cte_names.add(cte_name)

                projected_cols, allow_all = self._extract_select_projection_names(cte.this)
                alias_map[cte_name] = {
                    "kind" : "derived",
                    "table" : cte_name,
                    "columns": projected_cols,
                    "allow_all": allow_all,
                }
        # Physical tables
        for table in ast.find_all(exp.Table):
            table_name = table.name.lower() if table.name else None
            if not table_name:
                continue
            
            alias = table.alias_or_name.lower() if table.alias_or_name else None

            if table_name in cte_names:
                # CTE reference
                if alias:
                    alias_map[alias]= alias_map.get(table_name, {
                        "kind": "derived",
                        "table" : table_name,
                        "columns": set(),
                        "allow_all": True,
                    })
                continue
            base_tables.add(table_name)
            alias_map[table_name] = {
                    "kind": "table",
                    "table": table_name,
                    "columns": self.schema.get(table_name, set()),
                    "allow_all": False,
                }
            if alias:
                    alias_map[alias] = {
                        "kind": "table",
                        "table": table_name,
                        "columns": self.schema.get(table_name, set()),
                        "allow_all": False,
                    }
        # Derived tables: 
        for subq in ast.find_all(exp.Subquery):
            alias = subq.alias_or_name
            if not alias:
                continue
            alias = alias.lower()
            projected_cols, allow_all = self._extract_select_projection_names(subq.this)
            alias_map[alias] = {
                "kind": "derived",
                "table": alias,
                "columns": projected_cols,
                "allow_all": allow_all,
            }
        return alias_map, base_tables

                
    def validate(self, sql: str) -> list[ValidationResult]:
        try:
            ast = sqlglot.parse_one(sql, dialect = self.dialect)
        except Exception as e:
            return [ValidationResult(False,"schema","syntax",f"Schema validation error: {e}")]
        alias_map, base_tables = self._build_scope_maps(ast)
        
        unknown_tables = [t for t in base_tables if t not in self.schema]
        if unknown_tables:
            return [ValidationResult(False,"schema","tables",f"Unknown tables: {sorted(unknown_tables)}")] 
        
        column_errors = []

        visible_sources = dict(alias_map)

        physical_tables_in_query = {
            meta["table"] for meta in visible_sources.values() if meta["kind"] == "table"
        }

        single_table = next(iter(physical_tables_in_query)) if len(physical_tables_in_query) == 1 else None  
        select_aliases = self._collect_select_aliases(ast)    

        for col in ast.find_all(exp.Column):
            col_name = col.name.lower() if col.name else None
            qualifier = col.table.lower() if col.table else None

            if not col_name or col_name == "*":
                continue

            if col_name in select_aliases and not qualifier:
                continue

            if qualifier:
                resolved = visible_sources.get(qualifier)
                if not resolved:
                    column_errors.append(f"Unknown table alias: '{qualifier}' for column '{col_name}'")
                    continue
                if not resolved.get("allow_all", False) and col_name not in resolved["columns"]:
                    column_errors.append(f"Unknown column: '{col_name}' in source '{qualifier}'")
            else:
                # Unqualified column
                candidate_tables = sorted({
                    meta["table"] 
                    for  meta in visible_sources.values()
                    if meta.get("allow_all", False) or col_name in meta["columns"]
                })

                if len(candidate_tables) == 0:
                    if single_table and col_name in self.schema.get(single_table, set()):
                        pass
                    else:
                        column_errors.append(f"Unqualified column '{col_name}' not found in any referenced source.")
                elif len(candidate_tables) > 1:
                        column_errors.append(f"Ambiguous unqualified column '{col_name}' found in sources {candidate_tables}")                      
                    
        if column_errors:
            return [ValidationResult(False,"schema","columns", "; ".join(column_errors))]
        return [ValidationResult(True,"schema","all","OK")]
    
class LogicalValidator:
    def validate(self,question: str, sql: str) -> list[ValidationResult]:
        q = question.lower().strip()
        s= sql.lower().strip()

        errors = []
        # top N checks
        if re.search(r"\btop\s+5\b", q) and not re.search(r"\blimit\s+5\b", s):
            errors.append("Question asks for top 5, but SQL does not contain LIMIT 5.")

        if re.search(r"\btop\s+10\b", q) and not re.search(r"\blimit\s+10\b", s):
            errors.append("Question asks for top 10, but SQL does not contain LIMIT 10.")

        # count checks
        if re.search(r"\bhow\s+many\b", q) and not re.search(r"\bcount\s*\(", s):
            errors.append("Question asks for a count, but SQL does not use COUNT().")

        # total checks
        if re.search(r"\btotal\b", q) and not re.search(r"\b(sum|count)\s*\(", s):
            errors.append("Question asks for a total, but SQL does not use SUM() or COUNT().")

        # average checks
        if re.search(r"\baverage\b", q) and not re.search(r"\bavg\s*\(", s):
            errors.append("Question asks for an average, but SQL does not use AVG().")

        # average order value checks
        if re.search(r"\baverage\s+order\s+value\b", q):
            if re.search(r"\bavg\s*\(", s) and not re.search(r"\bsum\s*\(", s):
                errors.append(
                    "Average order value likely incorrect: expected SUM(...) per order first, "
                    "then AVG(order_total)."
                )

        # never / not placed checks
        if re.search(r"\bnever\s+placed\s+an\s+order\b", q) or re.search(r"\bhave\s+not\s+placed\s+an\s+order\b", q):
            if "left join" not in s and "not exists" not in s:
                errors.append(
                    "Question asks for customers with no orders, but SQL does not use LEFT JOIN ... IS NULL or NOT EXISTS."
                )

        # highest / lowest checks
        if re.search(r"\b(highest|top)\b", q):
            if "order by" not in s or "desc" not in s:
                errors.append("Question asks for highest/top values, but SQL may not sort in descending order.")

        if re.search(r"\blowest\b", q):
            if "order by" not in s or "asc" not in s:
                errors.append("Question asks for lowest values, but SQL may not sort in ascending order.")

        if errors:
            return [ValidationResult(False, "logical", "semantic", "; ".join(errors))]

        return [ValidationResult(True, "logical", "all", "OK")] 


class RBACValidator:
    def __init__(self,schema:dict[str,list[str]],role_permissions: dict, dialect: str = ""):
        self.schema = {t.lower(): {c.lower() for c in cols} for t, cols in schema.items()}
        self.role_permissions = {
            role: {
                table.lower(): (
                    "*" if cols == "*" else {c.lower() for c in cols}
                )
                for table, cols in perms.items()
            }
            for role, perms in role_permissions.items()
        }
        self.dialect = dialect or None

    def _build_alias_map(self, ast: exp.Expression):
       
        alias_map = {}
        cte_names = set()

        with_expr = ast.args.get("with")
        if with_expr:
            for cte in with_expr.find_all(exp.CTE):
                cte_name = cte.alias_or_name
                if cte_name:
                    cte_names.add(cte_name.lower())
                   
                for table in cte.find_all(exp.Table):
                    table_name = table.name.lower() if table.name else None
                    if not table_name or table_name in cte_names:
                        continue

                    alias = table.alias_or_name.lower() if table.alias_or_name else None
                    alias_map[table_name] = table_name
                    if alias:
                         alias_map[alias] = table_name
        for table in ast.find_all(exp.Table):
                table_name = table.name.lower() if table.name else None
                if not table_name or table_name in cte_names:
                    continue
                alias = table.alias_or_name.lower() if table.alias_or_name else None
                alias_map[table_name] = table_name
                if alias:
                    alias_map[alias] = table_name
        return alias_map
            
        
    def validate(self, sql:str, user_role :str) -> list[ValidationResult]:
        if user_role not in self.role_permissions:
            return [ValidationResult(False,"rbac","role",f"Unknown user role: {user_role}")]
        
        try:
            ast = sqlglot.parse_one(sql,dialect=self.dialect)
        except Exception as e:
            return [ValidationResult(False,"rbac","syntax",f"RBAC validation error: {e}")]
        
        permissions = self.role_permissions[user_role]
        alias_map = self._build_alias_map(ast)

        # Table access check

        referenced_tables = set(alias_map.values())
        for table in referenced_tables:
            if table not in permissions:
                return [
                    ValidationResult(
                        False,
                        "rbac",
                        "table",
                        f"Role '{user_role}' does not have access to table '{table}'"
                    )
                ]
        # Column access check across FULL AST
        for col_node in ast.find_all(exp.Column):
            col_name = col_node.name.lower() if col_node.name else None
            qualifier = col_node.table.lower() if col_node.table else None

            if not col_name or col_name == "*":
                continue
            # Qualified column: e.salary
            if qualifier:
                resolved_table = alias_map.get(qualifier)
                if not resolved_table:
                    continue
                allowed_cols = permissions.get(resolved_table)
                if allowed_cols != "*" and col_name not in allowed_cols:
                    return [
                        ValidationResult(
                            False,
                            "rbac",
                            "column",
                            f"Role '{user_role}' does not have access to column '{col_name}' in table '{resolved_table}'"
                        )
                    ]
            else:
                # Unqualified column 
                candidate_tables = [
                    table for table in referenced_tables
                    if col_name in self.schema.get(table,set()) ]
                if len(candidate_tables) == 1:
                    table = candidate_tables[0]
                    allowed_cols = permissions.get(table)
                    if allowed_cols != "*" and col_name not in allowed_cols:
                        return [
                            ValidationResult(
                                False,
                                "rbac",
                                "column",
                                f"Role '{user_role}' does not have access to column '{col_name}' in table '{table}'"

                            )
                        ]
                elif len(candidate_tables) > 1:
                    return [
                        ValidationResult(
                            False,
                            "rbac",
                            "column",
                            f"Ambiguous unqualified column '{col_name}' across tables {candidate_tables} "
                        )
                    ]
        return [ValidationResult(True,"rbac","all","OK")]
        


class ValidationPipeline:
    def __init__(self, schema: dict[str,list[str]],role_permissions: dict, dialect:str = "", sql_generator=None,prompt_engine=None,table_selector=None,):
        self.sql_cleaner = SQLCleaner()
        self.static_validator = StaticValidator(dialect=dialect)
        self.schema_validator = SchemaValidator(schema=schema,dialect=dialect)
        self.logical_validator = LogicalValidator()
        self.rbac_validator = RBACValidator(schema=schema,role_permissions=role_permissions,dialect=dialect)
        self.sql_generator = sql_generator
        self.prompt_engine = prompt_engine
        self.table_selector = table_selector

    def _run_checks(self, question: str, cleaned_sql: str, user_role: str):
        checks = []

        static_checks = self.static_validator.validate(cleaned_sql)
        checks.extend(static_checks)
        if any(not c.passed for c in static_checks):
            return False, checks
        
        schema_checks = self.schema_validator.validate(cleaned_sql)
        checks.extend(schema_checks)
        if any(not c.passed for c in schema_checks):
            return False, checks
        
        logical_checks = self.logical_validator.validate(question, cleaned_sql)
        checks.extend(logical_checks)
        if any(not c.passed for c in logical_checks):
            return False, checks
        rbac_checks = self.rbac_validator.validate(cleaned_sql, user_role)
        checks.extend(rbac_checks)
        if any(not c.passed for c in rbac_checks):
            return False, checks
        return True, checks
             
      
                                            
    def validate(self, question: str, sql: str, user_role: str) -> dict:
        cleaned_sql = self.sql_cleaner.clean(sql)
        passed, checks = self._run_checks(question, cleaned_sql, user_role)

        return {
            "passed": passed,
            "sql": cleaned_sql,
            "checks": checks,
            "errors": [c.message for c in checks if not c.passed],
        }
    def validate_with_repair(self, question: str, sql: str, user_role: str, max_repairs: int = 2) -> dict:
        cleaned_sql = self.sql_cleaner.clean(sql)
        result = self.validate(question, cleaned_sql, user_role)

        if result["passed"]:
            return result
        
        if not (self.sql_generator and self.prompt_engine and self.table_selector):
            return result
        
        current_sql = cleaned_sql
        all_attempts = [result]

        for _ in range(max_repairs):
            
            relevant_tables = self.table_selector.select_relevant_tables(question)
            repair_prompt = self.prompt_engine.build_repair_prompt(
                question=question,
                relevant_tables=relevant_tables,
                failed_sql=current_sql,
                errors=result["errors"],
            )

            repaired_sql = self.sql_generator.repair_sql(repair_prompt)
            repaired_sql = self.sql_cleaner.clean(repaired_sql)

            result = self.validate(question, repaired_sql, user_role)
            all_attempts.append(result)

            if result["passed"]:
                result["repair_attempts"] = all_attempts
                return result
            current_sql = repaired_sql
        
        result["repair_attempts"] = all_attempts
        result["all_errors"] = [a["errors"]for a in all_attempts]
        return result
        
class SafeSQLExecutor:
    def __init__(self, db_url:str, dialect: str = "postgres", statement_timeout_ms: int = 5000):
        self.engine = create_engine(db_url, pool_pre_ping=True)
        self.dialect = dialect
        self.statement_timeout_ms = statement_timeout_ms

    def _is_read_only_sql(self, sql: str) -> tuple[bool, str | None]:
        try:
            ast = sqlglot.parse_one(sql, dialect=self.dialect)
        except Exception as e:
            return False, f"SQL parse failed before execution: {e}"
        
        dangerous_patterns = tuple(
            node for node in [
                getattr(exp, "Delete", None),
                getattr(exp, "Update", None),
                getattr(exp, "Drop", None),
                getattr(exp, "Insert", None),
                getattr(exp, "Create", None),
                getattr(exp, "Alter", None),
                getattr(exp, "TruncateTable", None),
                getattr(exp, "Grant", None),
                getattr(exp, "Revoke", None),
                getattr(exp, "Command", None),
            ]
            if node is not None

        )

        for node in ast.walk():
            if isinstance(node, dangerous_patterns):
                return False, f"Blocked non-read-only operation before execution: {type(node).__name__}"
            
        if not ast.find(exp.Select):
                return False, "Blocked execution because query does not contain SELECT"
        
        return True, None


    def execute(self, sql: str, max_rows: int = 100) -> dict:
        is_safe, reason = self._is_read_only_sql(sql)
        if not is_safe:
            return {
                "passed": False,
                "rows": [],
                "row_count": 0,
                "error": reason,
            }
        try:
            with self.engine.connect() as conn:
                    #Postgresql stmt timeout
                with conn.begin():
                    if self.dialect == "postgres":
                        conn.execute(text(f"SET LOCAL statement_timeout = {int(self.statement_timeout_ms)}"))

                    result = conn.execute(text(sql))
                    rows = result.fetchmany(max_rows)
                return {
                        "passed": True,
                        "rows": [dict(row._mapping) for row in rows],
                        "row_count": len(rows),
                        "error": None,
                    }

        except Exception as e:
                return {
                    "passed": False,
                    "rows": [],
                    "row_count":0,
                    "error": str(e)
                }





                                                                                          
        



    

