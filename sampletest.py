import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from val_t2sql import (SchemaBuilder, TableSelector, PromptEngine, SQLGenerator,ValidationPipeline,SafeSQLExecutor,)
import streamlit as st
import pandas as pd


load_dotenv()
# st.write("DB_URL:", os.getenv("DB_URL"))
# st.write("BEDROCK_MODEL_ID:", os.getenv("BEDROCK_MODEL_ID"))
# st.write("AWS_REGION:", os.getenv("AWS_REGION"))
# st.write("AWS key loaded:", bool(os.getenv("AWS_ACCESS_KEY_ID")))
# st.write("AWS secret loaded:", bool(os.getenv("AWS_SECRET_ACCESS_KEY")))

db_url = os.getenv("DB_URL")
model_id = os.getenv("BEDROCK_MODEL_ID")
# print("DB_URL =", db_url)
# engine = create_engine(db_url, pool_pre_ping=True)
# inspector = inspect(engine)

# print(inspector.get_table_names())

st.set_page_config(page_title = "Text-to-SQL", layout = "wide")
st.title("Text to SQL")

def gen_ui(df: pd.DataFrame):
    cols = list(df.columns)
    # find text and numeric columns
    numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    text_cols    = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]

    st.subheader("Query Results")

    # Metric card
   
    if len(cols) == 1 and len(df) == 1:
        value = df.iloc[0, 0]
        label = cols[0].replace("_", " ").title()
        st.metric(label=label, value=value)

    # Line chart 
    elif (
        any(word in cols[0].lower()
            for word in ["date", "month", "year", "day", "time"])
        and len(numeric_cols) >= 1
    ):
        st.line_chart(df.set_index(cols[0])[value_col])

    #  Bar chart 
    elif (
        len(text_cols) >= 1
        and len(numeric_cols) >= 1
        and len(df) <= 20
    ):
       
        label_col = next(
            (c for c in text_cols if "name" in c.lower()),
            text_cols[0]
        )
       
        value_col = next(
            (c for c in numeric_cols if "id" not in c.lower()),
            numeric_cols[0]
        )
        st.bar_chart(df.set_index(label_col)[value_col])

    # Data table 
    else:
        st.dataframe(df, use_container_width=True)

def load_components():
    schema_builder = SchemaBuilder(db_url)
    table_selector = TableSelector(schema_builder)
    prompt_engine = PromptEngine(schema_builder)
    sql_generator = SQLGenerator(model_id=model_id)

    #  Build schema dictionary
    schema_dict = {
        table: [col["name"] for col in schema_builder.inspector.get_columns(table)]
        for table in schema_builder.inspector.get_table_names()
    }

    #  Role permissions

    sensitive_it = {"salary","bonus","bank_account","tax_id"}
    sensitive_se = { "contact_email","contact_phone","email","phone","mobile","salary","bonus","bank_account","tax_id","address","dob"}
    role_permissions = {
        "Admin": {table: "*" for table in schema_dict.keys()},
        "IT":{},
        "Software Engineer": {}
    }

    for table, cols in schema_dict.items():
        cols_set = set(cols)
        role_permissions["IT"][table] = {
            c for c in cols_set
            if c.lower() not in sensitive_it
        }
        role_permissions["Software Engineer"][table] = {
            c for c in cols_set
            if c.lower() not in sensitive_se
        }


    # Validate SQL
    validator = ValidationPipeline(
        schema=schema_dict,
        role_permissions=role_permissions,
        dialect="postgres",
        sql_generator=sql_generator,
        prompt_engine=prompt_engine,
        table_selector=table_selector,
    )
    # Safe executor

    executor = SafeSQLExecutor(db_url, dialect="postgres")

    return schema_builder, table_selector, prompt_engine, sql_generator, validator, executor


schema_builder, table_selector, prompt_engine, sql_generator, validator, executor = load_components()

with st.sidebar:
    st.header("Options")
    user_role = st.selectbox("Role", ["Admin", "IT","Analyst"],index=0)
    show_prompt = st.checkbox("Show Prompt", value=False)
    execute_after_validation = st.checkbox("Execute SQL after validation", value=True)
    show_tables = st.checkbox("Show Database Tables", value=False)
    max_repairs = st.number_input("Max repair attempts", min_value=0, max_value=5, value=2)

    if show_tables:
        st.write(schema_builder.inspector.get_table_names())


question = st.text_input("Ask a question")
run_button = st.button("Generate SQL")

if run_button:
    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    try:
        st.subheader("User Question")
        st.write(question)

        # 1. relevant tables
        relevant_tables = table_selector.select_relevant_tables(question)
        st.subheader("Relevant Tables")
        st.write(relevant_tables if relevant_tables else "No relevant tables found.")

        # 2. prompt
        prompt = prompt_engine.build_prompt(question, relevant_tables)

        if show_prompt:
            st.subheader("Prompt")
            st.code(prompt, language="text")

        # 3. generate sql
        with st.spinner("Generating SQL..."):
            generated_sql = sql_generator.generate_sql(prompt)

        st.subheader("Generated SQL")
        st.code(generated_sql, language="sql")

        # 4. validate sql
        #  pass both question and sql because LogicalValidator needs both
        validation_result = validator.validate(question, generated_sql, user_role=user_role)

        st.subheader("Validation Result")
        st.write("Passed:", validation_result["passed"])
        st.subheader("Final SQL After Validation / Repair")
        st.code(validation_result["sql"], language="sql")

        if "repair_attempts" in validation_result:
            st.subheader("Repair Attempts")
            for i, attempt in enumerate(validation_result["repair_attempts"], start=1):
                st.markdown(f"**Attempt {i}**")
                st.code(attempt["sql"], language="sql")
                st.write("Passed:", attempt["passed"])
                if attempt["errors"]:
                    for err in attempt["errors"]:
                        st.error(err)

        if validation_result["errors"]:
            for err in validation_result["errors"]:
                st.error(err)
        else:
            st.success("Validation passed")

            # 5. safe sql execution
            if execute_after_validation:
                with st.spinner("Executing SQL safely..."):
                    execution_result = executor.execute(validation_result["sql"])

                st.subheader("Execution Result")
                st.write("Passed:", execution_result["passed"])
                st.write("Row count:", execution_result["row_count"])

                if execution_result["error"]:
                    st.error(f"Execution error: {execution_result['error']}")
                else:
                    rows = execution_result["rows"]
                    if rows:
                        df = pd.DataFrame(rows)
                        for col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors = 'ignore')
                        gen_ui(df)
                    else:
                        st.info("Query executed successfully, but no rows returned.")

    except Exception as e:
        st.error(f"Error: {e}")
