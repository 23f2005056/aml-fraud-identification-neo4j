import os
import sys
import numpy as np
import pandas as pd
import duckdb
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase
import plotly.graph_objects as go
import plotly.express as px

# =======================================================
# 1. SETUP AND CONFIGURATION
# =======================================================

# Set Streamlit config
st.set_page_config(
    page_title="AML Sentinel",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment
load_dotenv()
ROOT = Path(os.getcwd())

# Constants
MODEL_THRESHOLD = 0.806424  # From model_comparison.json
DASHBOARD_DATA = ROOT / "data/processed/dashboard_alerts.parquet"
SHAP_DIR = ROOT / "reports/shap"

# Color theme
PRIMARY_COLOR = "#0e416c"
SECONDARY_COLOR = "#f85a40"
BACKGROUND_COLOR = "#0a2540"
CARD_COLOR = "#162e47"

# Configure visual theme
st.markdown(f"""
    <style>
        /* Main page */
        .stApp {{ background-color: {BACKGROUND_COLOR}; }}
        .css-1v3fvcr {{ color: #e7f1fa; }}

        /* Headers */
        h1, h2, h3, h4, h5, h6 {{ color: white; }}

        /* Cards */
        .stMetric {{ background-color: {CARD_COLOR}; }}
        .metric-wrapper {{ background-color: transparent; }}
        .stMetricLabel {{ color: #c3d7ef; }}
        .stMetricValue {{ color: #f8f9fa; }}
        .stDataFrame {{ background-color: {CARD_COLOR}; }}

        /* Sidebar */
        .css-1d391kg {{ background-color: {PRIMARY_COLOR}; }}

        /* Buttons */
        .stButton>button {{ background-color: {SECONDARY_COLOR}; color: white; }}
    </style>
""", unsafe_allow_html=True)


# =======================================================
# 2. UTILITY FUNCTIONS
# =======================================================

def load_alert_data():
    """Load the dashboard alert data"""
    try:
        if not DASHBOARD_DATA.exists():
            raise FileNotFoundError("Dashboard alerts file not found")

        df = duckdb.sql(f"""
            SELECT transaction_id, timestamp,
                   sender_account, receiver_account,
                   amount_paid, payment_currency,
                   amount_received, receiving_currency,
                   payment_format, is_self_transfer_flag,
                   cross_bank_flag, model_risk_score,
                   is_laundering
            FROM read_parquet('{str(DASHBOARD_DATA)}')
            ORDER BY model_risk_score DESC
        """).df()

        return df
    except Exception as e:
        st.error(f"Failed to load alert data: {str(e)}")
        return pd.DataFrame()


def get_neo4j_driver():
    """Connect using the existing NEO4J_AUTH value in .env."""
    try:
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        auth_value = os.getenv("NEO4J_AUTH", "")

        if "/" not in auth_value:
            st.warning(
                "Neo4j authentication configuration is unavailable."
            )
            return None

        username, password = auth_value.split("/", 1)

        if not username or not password:
            st.warning("Neo4j authentication configuration is incomplete.")
            return None

        driver = GraphDatabase.driver(
            uri,
            auth=(username, password)
        )

        driver.verify_connectivity()
        return driver

    except Exception as exc:
        st.warning(
            f"Neo4j is currently unavailable: {type(exc).__name__}"
        )
        return None



def get_account_network(tx, transaction_id, limit=8):
    """
    Retrieve a selected transaction and its surrounding account activity.

    The time window includes the 60 minutes before the selected transfer.
    """
    query = """
    MATCH (sender:Account)-[:SENT]->
          (tx:Transaction {transaction_id: $tx_id})
          -[:RECEIVED_BY]->(receiver:Account)

    CALL {
        WITH sender, tx

        OPTIONAL MATCH (sender)-[:SENT]->
                       (out_tx:Transaction)-[:RECEIVED_BY]->
                       (out_receiver:Account)

        WHERE out_tx <> tx
          AND out_tx.timestamp >= tx.timestamp - duration({minutes: 60})
          AND out_tx.timestamp <= tx.timestamp

        WITH out_tx, out_receiver
        ORDER BY out_tx.timestamp DESC
        LIMIT $limit

        RETURN collect(
            CASE
                WHEN out_tx IS NULL THEN null
                ELSE {
                    transaction: properties(out_tx),
                    counterparty: properties(out_receiver)
                }
            END
        ) AS recent_outgoing
    }

    CALL {
        WITH receiver, tx

        OPTIONAL MATCH (in_sender:Account)-[:SENT]->
                       (in_tx:Transaction)-[:RECEIVED_BY]->
                       (receiver)

        WHERE in_tx <> tx
          AND in_tx.timestamp >= tx.timestamp - duration({minutes: 60})
          AND in_tx.timestamp <= tx.timestamp

        WITH in_tx, in_sender
        ORDER BY in_tx.timestamp DESC
        LIMIT $limit

        RETURN collect(
            CASE
                WHEN in_tx IS NULL THEN null
                ELSE {
                    transaction: properties(in_tx),
                    counterparty: properties(in_sender)
                }
            END
        ) AS recent_incoming
    }

    RETURN
        properties(sender) AS sender,
        properties(tx) AS tx,
        properties(receiver) AS receiver,
        recent_outgoing,
        recent_incoming
    """

    result = tx.run(
        query,
        tx_id=transaction_id,
        limit=max(1, min(int(limit), 15))
    )

    record = result.single()
    return dict(record) if record else None


def create_network_graph(network_data):
    """Build an interactive Plotly account and transaction network."""

    if not network_data:
        return None

    sender = network_data.get("sender") or {}
    selected_tx = network_data.get("tx") or {}
    receiver = network_data.get("receiver") or {}

    if not (
        sender.get("account_id")
        and selected_tx.get("transaction_id")
        and receiver.get("account_id")
    ):
        return None

    nodes = {}
    positions = {}
    edges = set()

    def add_account(account, role, position):
        account_id = account.get("account_id")

        if not account_id:
            return None

        node_id = f"account::{account_id}"

        if node_id not in nodes:
            account_number = account.get("account_number") or account_id
            bank_id = account.get("bank_id", "Unknown")

            nodes[node_id] = {
                "kind": "account",
                "label": f"{role}\n{account_number}",
                "hover": (
                    f"{role}<br>"
                    f"Account ID: {account_id}<br>"
                    f"Bank ID: {bank_id}"
                )
            }

            positions[node_id] = position

        return node_id

    def add_transaction(transaction, role, position, selected=False):
        transaction_id = transaction.get("transaction_id")

        if not transaction_id:
            return None

        node_id = f"transaction::{transaction_id}"

        if node_id not in nodes:
            payment_format = transaction.get("payment_format") or "Transfer"
            amount = transaction.get("amount_paid")
            currency = transaction.get("payment_currency") or ""

            try:
                amount_text = f"{float(amount):,.2f} {currency}".strip()
            except (TypeError, ValueError):
                amount_text = "Amount unavailable"

            label = (
                f"SELECTED\n{payment_format}\n{amount_text}"
                if selected
                else f"{role}\n{payment_format}\n{amount_text}"
            )

            nodes[node_id] = {
                "kind": "selected" if selected else "transaction",
                "label": label,
                "hover": (
                    f"{role}<br>"
                    f"Transaction ID: {transaction_id}<br>"
                    f"Amount: {amount_text}<br>"
                    f"Timestamp: {transaction.get('timestamp', 'Unknown')}"
                )
            }

            positions[node_id] = position

        return node_id

    # Central transaction path.
    sender_id = add_account(sender, "SENDER", (-1.5, 0))
    selected_id = add_transaction(
        selected_tx, "SELECTED", (0, 0), selected=True
    )
    receiver_id = add_account(receiver, "RECEIVER", (1.5, 0))

    edges.add((sender_id, selected_id))
    edges.add((selected_id, receiver_id))

    # Other transfers sent by the selected sender.
    outgoing = [
        item for item in (network_data.get("recent_outgoing") or [])
        if item and item.get("transaction") and item.get("counterparty")
    ]

    for i, item in enumerate(outgoing):
        y = (i - (len(outgoing) - 1) / 2) * 0.95

        related_tx_id = add_transaction(
            item["transaction"],
            "OUTGOING",
            (-2.8, y)
        )

        counterparty_id = add_account(
            item["counterparty"],
            "OUTGOING COUNTERPARTY",
            (-4.1, y)
        )

        if related_tx_id and counterparty_id:
            edges.add((sender_id, related_tx_id))
            edges.add((related_tx_id, counterparty_id))

    # Other transfers received by the selected receiver.
    incoming = [
        item for item in (network_data.get("recent_incoming") or [])
        if item and item.get("transaction") and item.get("counterparty")
    ]

    for i, item in enumerate(incoming):
        y = (i - (len(incoming) - 1) / 2) * 0.95

        counterparty_id = add_account(
            item["counterparty"],
            "INCOMING COUNTERPARTY",
            (4.1, y)
        )

        related_tx_id = add_transaction(
            item["transaction"],
            "INCOMING",
            (2.8, y)
        )

        if counterparty_id and related_tx_id:
            edges.add((counterparty_id, related_tx_id))
            edges.add((related_tx_id, receiver_id))

    # Construct relationship lines.
    edge_x = []
    edge_y = []

    for source_id, target_id in edges:
        x1, y1 = positions[source_id]
        x2, y2 = positions[target_id]

        edge_x.extend([x1, x2, None])
        edge_y.extend([y1, y2, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=1.5, color="#8994A5"),
        hoverinfo="skip"
    )

    # Construct account and transaction nodes.
    node_ids = list(nodes.keys())

    node_trace = go.Scatter(
        x=[positions[node_id][0] for node_id in node_ids],
        y=[positions[node_id][1] for node_id in node_ids],
        mode="markers+text",
        text=[nodes[node_id]["label"] for node_id in node_ids],
        textposition="bottom center",
        textfont=dict(size=9),
        hovertext=[nodes[node_id]["hover"] for node_id in node_ids],
        hovertemplate="%{hovertext}<extra></extra>",
        marker=dict(
            size=[
                32 if nodes[node_id]["kind"] == "account"
                else 25
                for node_id in node_ids
            ],
            color=[
                "#4C9AFF"
                if nodes[node_id]["kind"] == "account"
                else "#D946EF"
                if nodes[node_id]["kind"] == "selected"
                else "#F59E0B"
                for node_id in node_ids
            ],
            line=dict(width=1, color="white")
        )
    )

    max_y = max(
        (abs(position[1]) for position in positions.values()),
        default=1
    )

    fig = go.Figure(
        data=[edge_trace, node_trace]
    )

    fig.update_layout(
        title=dict(
            text="Transaction Network — Selected Transfer and 60-Minute Activity",
            x=0.02
        ),
        showlegend=False,
        hovermode="closest",
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[-5, 5]
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[-max(2.5, max_y + 1), max(2.5, max_y + 1)],
            scaleanchor="x",
            scaleratio=1
        ),
        margin=dict(l=20, r=20, t=55, b=20),
        height=650,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )

    return fig


# =======================================================
# 3. PAGE SECTION: OVERVIEW
# =======================================================
def overview_page(alert_data):
    """Renders the dashboard overview page"""
    with st.expander("System Description", expanded=True):
        st.markdown(
            "**AML Sentinel: AI-powered Anti-Money Laundering Transaction Monitoring**\n\n"
            "*Synthetic Research Prototype - Not for Regulatory Use*\n\n"
            "This dashboard demonstrates an AI-powered transaction monitoring system "
            "using financial graph analytics with Neo4j. Risk scores are generated "
            "by an XGBoost model trained on synthetic transaction data."
        )

        st.info(
            "The Neo4j graph covers only a three-hour transaction sample.",
            icon="⚠️",
        )

    # KPIs
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Alerts", len(alert_data))

    high_risk = len(alert_data[alert_data['model_risk_score'] >= MODEL_THRESHOLD])
    col2.metric("High Risk Alerts", high_risk)

    total_accounts = len(set(alert_data['sender_account']).union(set(alert_data['receiver_account'])))
    col3.metric("Unique Accounts", total_accounts)

    col4.metric("Avg Risk Score", f"{alert_data['model_risk_score'].mean():.3f}")

    with col5:
        st.write("Risk Threshold")
        st.write(f"{MODEL_THRESHOLD:.4f}")

    st.divider()

    # Risk score distribution
    col1, col2 = st.columns(2)
    with col1:
        st.write("### Risk Distribution")
        fig = px.histogram(
            alert_data,
            x='model_risk_score',
            nbins=20,
            color_discrete_sequence=['#f85a40'])
        fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=300)
        fig.update_xaxes(title="Risk Score")
        fig.update_yaxes(title="Alerts")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.write("### Payment Formats")
        payment_counts = alert_data['payment_format'].value_counts().reset_index()
        payment_counts.columns = ['Format', 'Count']
        fig = px.pie(
            payment_counts,
            names='Format',
            values='Count',
            hole=0.4,
            color_discrete_sequence=px.colors.sequential.Blues_r)
        fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=300)
        st.plotly_chart(fig, use_container_width=True)

    # Top alerts table
    st.write("### Highest Risk Alerts")
    top_alerts = alert_data[['transaction_id', 'timestamp', 'sender_account',
                            'receiver_account', 'amount_paid', 'model_risk_score']]
    top_alerts['model_risk_score'] = top_alerts['model_risk_score'].round(4)
    st.dataframe(top_alerts.head(10), use_container_width=True, hide_index=True)


# =======================================================
# 4. PAGE SECTION: ALERT QUEUE
# =======================================================
def alert_queue_page(alert_data):
    """Renders the alert queue and filters"""
    col1, col2 = st.columns(2)

    # Filter UI
    with st.sidebar:
        st.header("Alert Filters")

        # Risk score filter
        risk_range = st.slider(
            "Risk Score Range",
            0.0, 1.0,
            (0.5, 1.0),
            step=0.01
        )

        # Payment format filter
        all_formats = alert_data['payment_format'].unique().tolist()
        selected_formats = st.multiselect(
            "Payment Formats",
            all_formats,
            default=all_formats
        )

        # Account filters
        sender_account = st.text_input("Sender Account ID")
        receiver_account = st.text_input("Receiver Account ID")

        # Transaction ID search
        transaction_id = st.text_input("Transaction ID")

    # Apply filters
    filtered = alert_data[
        (alert_data['model_risk_score'] >= risk_range[0]) &
        (alert_data['model_risk_score'] <= risk_range[1]) &
        (alert_data['payment_format'].isin(selected_formats))
    ]

    if sender_account:
        filtered = filtered[filtered['sender_account'].str.contains(sender_account)]

    if receiver_account:
        filtered = filtered[filtered['receiver_account'].str.contains(receiver_account)]

    if transaction_id:
        filtered = filtered[filtered['transaction_id'].str.contains(transaction_id)]

    # Display results
    st.write(f"### Alert Queue ({len(filtered)} Transactions)")

    # Table columns
    columns = [
        'transaction_id', 'timestamp', 'sender_account',
        'receiver_account', 'amount_paid', 'payment_currency',
        'payment_format', 'model_risk_score'
    ]

    # Create selection interface
    st.write("Select a transaction to investigate:")
    selected_id = st.selectbox(
        "Transaction ID",
        options=filtered['transaction_id'].tolist(),
        key="transaction_selector_widget",
        label_visibility="collapsed"
    )

    # Store selection
    st.session_state['selected_transaction'] = selected_id

    # Display table
    st.dataframe(filtered[columns], use_container_width=True, hide_index=True)


# =======================================================
# 5. PAGE SECTION: TRANSACTION INVESTIGATION
# =======================================================
def transaction_page(alert_data):
    """Renders detailed transaction information"""
    if 'selected_transaction' not in st.session_state:
        st.warning("Select a transaction from the Alert Queue")
        return

    tx_id = st.session_state['selected_transaction']
    matching_transaction = alert_data[
        alert_data["transaction_id"].astype(str).str.strip()
        == str(tx_id).strip()
    ]

    if matching_transaction.empty:
        st.error(f"Transaction {tx_id!r} was not found in dashboard data.")
        st.info(f"{len(alert_data):,} transactions are currently loaded.")
        return

    transaction = matching_transaction.iloc[0]

    st.title(f"Transaction Investigation: {tx_id}")
    st.divider()

    # Transaction details
    col1, col2 = st.columns(2)
    with col1:
        st.write("#### Transaction Details")
        st.write("Timestamp:", pd.to_datetime(transaction["timestamp"]).strftime("%Y-%m-%d %H:%M:%S"))

        col1a, col1b = st.columns(2)
        col1a.metric("Sender Account", transaction['sender_account'])
        col1b.metric("Receiver Account", transaction['receiver_account'])

        col1a.metric("Amount Paid", f"{transaction['amount_paid']} {transaction['payment_currency']}")
        col1b.metric("Amount Received", f"{transaction['amount_received']} {transaction['receiving_currency']}")

        col1a.metric("Payment Format", transaction['payment_format'])
        col1b.metric("Cross Bank", "Yes" if transaction['cross_bank_flag'] else "No")

        st.metric("Self Transfer", "Yes" if transaction['is_self_transfer_flag'] else "No")

    # Risk score visualization
    with col2:
        st.write("#### Risk Evaluation")

        # Risk score gauge
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = transaction['model_risk_score'],
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Model Risk Score"},
            gauge = {
                'axis': {'range': [0, 1], 'tickwidth': 1},
                'steps' : [
                    {'range': [0, MODEL_THRESHOLD-0.2], 'color': "green"},
                    {'range': [MODEL_THRESHOLD-0.2, MODEL_THRESHOLD], 'color': "orange"},
                    {'range': [MODEL_THRESHOLD, 1], 'color': "red"}],
                'threshold' : {
                    'line': {'color': "white", 'width': 4},
                    'thickness': 0.75,
                    'value': MODEL_THRESHOLD}}))

        fig.update_layout(
            height=350,
            margin=dict(l=20, r=20, t=50, b=20))

        st.plotly_chart(fig, use_container_width=True)

        # Ground truth toggle
        if st.toggle("Show Synthetic Ground Truth (Evaluation Only)"):
            laundering = "Positive" if transaction['is_laundering'] else "Negative"
            st.info(f"Laundering Label: {laundering}")


# =======================================================
# 6. PAGE SECTION: ACCOUNT NETWORK
# =======================================================

def account_network_page(alert_data):
    """Render the Neo4j account-network investigation page."""

    if "selected_transaction" not in st.session_state:
        st.warning("Select a transaction from the Alert Queue first.")
        return

    tx_id = st.session_state["selected_transaction"]

    if tx_id not in set(alert_data["transaction_id"].values):
        st.warning("The selected transaction is not present in the dashboard data.")
        return

    driver = get_neo4j_driver()

    if not driver:
        st.error("Neo4j is unavailable. Check that the database is running.")
        return

    network_data = None

    try:
        with driver.session() as session:
            network_data = session.execute_read(
                get_account_network,
                tx_id,
                limit=8
            )

    except Exception as exc:
        st.error(
            f"Failed to query the Neo4j network: "
            f"{type(exc).__name__}: {exc}"
        )
        return

    finally:
        driver.close()

    if not network_data:
        st.warning(
            "The selected transaction was not found in the Neo4j graph."
        )
        return

    st.title(f"Account Network Analysis")
    st.caption(f"Selected transaction: {tx_id}")

    outgoing = network_data.get("recent_outgoing") or []
    incoming = network_data.get("recent_incoming") or []

    st.info(
        "This graph shows the selected transfer and up to eight other "
        "incoming and outgoing transfers from the preceding 60 minutes. "
        "The underlying Neo4j graph contains only a three-hour sample."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Related Outgoing Transfers", len(outgoing))
    col2.metric("Related Incoming Transfers", len(incoming))
    col3.metric("Total Related Transfers", len(outgoing) + len(incoming))

    st.markdown(
        "**Graph legend:** Blue = Account | Orange = Related transaction "
        "| Magenta = Selected transaction"
    )

    fig = create_network_graph(network_data)

    if fig:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Could not construct the transaction network.")

    def flatten_transactions(items):
        rows = []

        for item in items:
            transaction = item.get("transaction") or {}
            counterparty = item.get("counterparty") or {}

            rows.append({
                "Transaction ID": transaction.get("transaction_id"),
                "Timestamp": str(transaction.get("timestamp", "")),
                "Amount Paid": transaction.get("amount_paid"),
                "Currency": transaction.get("payment_currency"),
                "Payment Format": transaction.get("payment_format"),
                "Counterparty Account": counterparty.get("account_id")
            })

        return pd.DataFrame(rows)

    st.divider()
    st.subheader("Related Transaction Details")

    left, right = st.columns(2)

    with left:
        st.markdown("#### Outgoing from selected sender")
        outgoing_df = flatten_transactions(outgoing)

        if outgoing_df.empty:
            st.caption("No other outgoing transfers found in this time window.")
        else:
            st.dataframe(
                outgoing_df,
                use_container_width=True,
                hide_index=True
            )

    with right:
        st.markdown("#### Incoming to selected receiver")
        incoming_df = flatten_transactions(incoming)

        if incoming_df.empty:
            st.caption("No other incoming transfers found in this time window.")
        else:
            st.dataframe(
                incoming_df,
                use_container_width=True,
                hide_index=True
            )


# =======================================================
# 7. MAIN APPLICATION
# =======================================================
def main():
    """Main application function"""
    # Load alert data
    alert_data = load_alert_data()

    # Set up navigation
    st.sidebar.title("AML SENTINEL")
    st.sidebar.caption("AI-powered Transaction Monitoring & Investigation Platform")

    if not alert_data.empty:
        # Sidebar navigation
        page = st.sidebar.selectbox(
            "Select Dashboard Section",
            options=["Overview", "Alert Queue", "Transaction Investigation", "Account Network"],
            index=0
        )

        # Navigation
        if page == "Overview":
            overview_page(alert_data)
        elif page == "Alert Queue":
            sel_row = st.session_state.get('selected_row')
            alert_queue_page(alert_data)

            # Simple transaction selection

        elif page == "Transaction Investigation":
            transaction_page(alert_data)
        elif page == "Account Network":
            account_network_page(alert_data)

        st.sidebar.divider()
    else:
        st.error("No alert data available. Run the preparation script first.")

    # Database info and commands
    st.sidebar.markdown("### Database Management")
    st.sidebar.info("Neo4j Browser: [Open Neo4j Browser](http://localhost:7474)")
    st.sidebar.code("docker compose up -d", language="bash")
    st.sidebar.caption("Run this command to start Neo4j if it's not running")

    st.sidebar.divider()
    st.sidebar.markdown("### Project Information")
    st.sidebar.caption(f"Data Period: September 7, 16:00-17:00 • Alerts: {len(alert_data)}")


if __name__ == "__main__":
    main()
