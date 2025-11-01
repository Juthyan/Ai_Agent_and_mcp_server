# tools.py - Enhanced with Fuzzy Matching, Error Handling, and Audit Logging
import logging
from typing import List, Dict, Any, Optional
import pandas as pd
import json
from datetime import datetime, timedelta
from pathlib import Path
from difflib import get_close_matches

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
# NOTE: Update this path to your local file location
VIRTUAL_DATA_PATH = r"C:\Users\priya\Desktop\October talks\tools\quickbite_order_details.csv"

# Constants for QuickBite Delivery
ELIGIBLE_DELIVERY_METHODS_FOR_LATE_REFUND = ["RUSH"] 
ELIGIBLE_REASONS = ["MISSING", "QUALITY"] 

# Fraud tracking configuration
FRAUD_DATA_DIR = Path("data/fraud_tracking")
YELLOWLIST_FILE = FRAUD_DATA_DIR / "yellowlist.json"
FRAUD_LOG_FILE = FRAUD_DATA_DIR / "fraud_indicators.json"
REFUND_HISTORY_FILE = FRAUD_DATA_DIR / "refund_history.json"
MONITORING_LIST_FILE = FRAUD_DATA_DIR / "monitoring_list.json"
AUDIT_LOG_FILE = FRAUD_DATA_DIR / "audit_log.json"

# Fraud risk thresholds
FRAUD_THRESHOLD_HIGH = 50
FRAUD_THRESHOLD_MEDIUM = 25
MAX_REFUNDS_30_DAYS = 3

# Fuzzy matching threshold (0.0 to 1.0)
FUZZY_MATCH_THRESHOLD = 0.6

# ----------------------------------------------------------------------
# GLOBAL DATA STRUCTURES
# ----------------------------------------------------------------------
ORDER_DETAILS_DF = None
DELIVERY_STATUS_DF = None 

# ----------------------------------------------------------------------
# INITIALIZATION FUNCTIONS
# ----------------------------------------------------------------------

def calculate_subtotal(df):
    """Calculates FoodSubtotal and TotalAmount from itemized costs."""
    costs = df['ItemCosts'].str.split('|').apply(lambda x: [float(c) for c in x if c])
    df['FoodSubtotal'] = costs.apply(sum)
    df['TotalAmount'] = df['FoodSubtotal'] + df['DeliveryFee']
    return df

def _initialize_data():
    """Initialize order data and fraud tracking files with comprehensive error handling."""
    global ORDER_DETAILS_DF, DELIVERY_STATUS_DF
    
    try:
        # Check if file exists
        data_path = Path(VIRTUAL_DATA_PATH)
        if not data_path.exists():
            error_msg = (
                f"\n{'='*70}\n"
                f"CRITICAL ERROR: Order data file not found!\n"
                f"{'='*70}\n"
                f"Expected location: {VIRTUAL_DATA_PATH}\n"
                f"Current working directory: {Path.cwd()}\n"
                f"\nPlease either:\n"
                f"1. Update VIRTUAL_DATA_PATH in tools.py to the correct location\n"
                f"2. Place quickbite_order_details.csv at the expected location\n"
                f"{'='*70}\n"
            )
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        # Load data
        df_orders = pd.read_csv(VIRTUAL_DATA_PATH)
        logger.info(f"✅ Successfully loaded {len(df_orders)} orders from: {VIRTUAL_DATA_PATH}")
        
        # Validate required columns
        required_columns = ['CustomerName', 'OrderID', 'ItemsOrdered', 'ItemCosts', 
                          'DeliveryFee', 'DeliveryMethod', 'IncidentNotes']
        missing_columns = [col for col in required_columns if col not in df_orders.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Calculate subtotals
        df_orders = calculate_subtotal(df_orders)
        logger.info(f"✅ Calculated subtotals for {len(df_orders)} orders")
        
        # Set global DataFrames
        ORDER_DETAILS_DF = df_orders.set_index('CustomerName')
        DELIVERY_STATUS_DF = df_orders[['OrderID', 'IncidentNotes']].set_index('OrderID')
        
        # Initialize fraud tracking
        _ensure_fraud_tracking_files()
        
        logger.info("✅ QuickBite Refund System initialized successfully")
        
    except FileNotFoundError:
        raise
    except Exception as e:
        logger.error(f"❌ Error during initialization: {e}")
        raise

def _ensure_fraud_tracking_files():
    """Ensure fraud tracking files and directory exist."""
    try:
        FRAUD_DATA_DIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"✅ Fraud tracking directory ready: {FRAUD_DATA_DIR}")
        
        for file_path in [YELLOWLIST_FILE, FRAUD_LOG_FILE, REFUND_HISTORY_FILE, 
                         MONITORING_LIST_FILE, AUDIT_LOG_FILE]:
            if not file_path.exists():
                with open(file_path, 'w') as f:
                    json.dump([], f)
                logger.info(f"✅ Created tracking file: {file_path.name}")
    except Exception as e:
        logger.error(f"❌ Error creating fraud tracking files: {e}")
        raise

# Initialize data when module loads
_initialize_data()

# ----------------------------------------------------------------------
# SIMULATED REFUND POLICY MATRIX 
# ----------------------------------------------------------------------
REFUND_POLICY_EXCEL = {
    "QUALITY_RESTAURANT": {"eligible": True, "action": "100% item cost refund"},
    "QUALITY_DELIVERY": {"eligible": True, "action": "100% item cost refund"},
    "MISSING_RESTAURANT": {"eligible": True, "action": "100% item cost refund"},
    "MISSING_DELIVERY": {"eligible": True, "action": "100% item cost refund"},
    "LATE_RUSH": {"eligible": True, "action": "100% delivery fee refund"},
    "LATE_STANDARD": {"eligible": False, "action": "No Refund"},
    "OTHER": {"eligible": False, "action": "Escalate to Tier 2"}
}

# ----------------------------------------------------------------------
# UTILITY FUNCTIONS
# ----------------------------------------------------------------------

def _load_json_file(file_path: Path) -> List[Dict]:
    """Safely load JSON file with error handling."""
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.warning(f"File not found: {file_path}, creating new file")
        with open(file_path, 'w') as f:
            json.dump([], f)
        return []
    except json.JSONDecodeError:
        logger.error(f"Invalid JSON in {file_path}, resetting file")
        with open(file_path, 'w') as f:
            json.dump([], f)
        return []

def _save_json_file(file_path: Path, data: List[Dict]):
    """Safely save JSON file with error handling."""
    try:
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.error(f"Error saving to {file_path}: {e}")

def find_item_match(claimed_item: str, order_items: List[str]) -> Optional[str]:
    """
    Find closest match for item name using fuzzy matching.
    Returns the original item name from the order if a match is found.
    """
    if not claimed_item or not order_items:
        return None
    
    # First try exact match (case-insensitive)
    claimed_lower = claimed_item.strip().lower()
    for item in order_items:
        if item.strip().lower() == claimed_lower:
            return item.strip()
    
    # Try fuzzy matching
    order_items_lower = [item.strip().lower() for item in order_items]
    matches = get_close_matches(claimed_lower, order_items_lower, n=1, cutoff=FUZZY_MATCH_THRESHOLD)
    
    if matches:
        # Return the original casing from order_items
        match_index = order_items_lower.index(matches[0])
        logger.info(f"Fuzzy match: '{claimed_item}' -> '{order_items[match_index]}'")
        return order_items[match_index].strip()
    
    logger.warning(f"No match found for '{claimed_item}' in {order_items}")
    return None

def log_audit_trail(customer_name: str, order_id: str, action: str, 
                   amount: float = 0.0, outcome: str = "", metadata: Dict = None):
    """
    Log all transactions for comprehensive audit trail.
    """
    try:
        audit_log = _load_json_file(AUDIT_LOG_FILE)
        
        audit_entry = {
            "timestamp": datetime.now().isoformat(),
            "customer_name": customer_name,
            "order_id": order_id,
            "action": action,
            "amount": amount,
            "outcome": outcome,
            "metadata": metadata or {}
        }
        
        audit_log.append(audit_entry)
        _save_json_file(AUDIT_LOG_FILE, audit_log)
        
        logger.info(f"📝 Audit: {action} - {customer_name} - Order {order_id} - ${amount}")
    except Exception as e:
        logger.error(f"❌ Error logging audit trail: {e}")


def get_purchase_history(purchaser: str) -> List[Dict[str, Any]]:
    """
    Retrieve purchase history and itemized details from ORDER_DETAILS_DF.
    Returns list of order dictionaries.
    """
    purchaser = purchaser.strip().title()
    logger.info(f"🔍 Retrieving purchase history for: {purchaser}")

    if ORDER_DETAILS_DF is None:
        logger.error("❌ DataFrames not initialized")
        return []

    try:
        history_df = ORDER_DETAILS_DF.loc[[purchaser]].reset_index()
        logger.info(f"✅ Found {len(history_df)} orders for {purchaser}")
        
        # Log audit trail
        log_audit_trail(purchaser, "N/A", "PURCHASE_HISTORY_LOOKUP", 
                       outcome=f"Found {len(history_df)} orders")
        
        return history_df.to_dict('records')
    except KeyError:
        logger.warning(f"⚠️  No purchase history found for: {purchaser}")
        log_audit_trail(purchaser, "N/A", "PURCHASE_HISTORY_LOOKUP", 
                       outcome="No orders found")
        return []

def determine_fault(order_id: str, claim_reason_code: str) -> str:
    """
    Checks DELIVERY_STATUS_DF to determine if fault is Restaurant or Delivery.
    Returns: "RESTAURANT", "DELIVERY", or "UNKNOWN"
    """
    logger.info(f"🔍 Determining fault for order {order_id}, reason: {claim_reason_code}")
    
    if DELIVERY_STATUS_DF is None:
        logger.error("❌ DELIVERY_STATUS_DF not initialized")
        return "UNKNOWN"

    try:
        incident_notes = DELIVERY_STATUS_DF.loc[order_id, 'IncidentNotes'].upper()
    except Exception as e:
        logger.warning(f"⚠️  No incident notes found for {order_id}: {e}")
        incident_notes = ""

    fault = "UNKNOWN"
    
    if claim_reason_code == "QUALITY":
        if any(keyword in incident_notes for keyword in 
               ["SPILLED", "BROKEN", "TILTING", "DROPPED"]):
            fault = "DELIVERY"
        elif any(keyword in incident_notes for keyword in 
                ["WAIT AT RESTAURANT", "UNDERCOOKED", "RAW", "MIXED UP PREPARATION", "BURNT"]):
            fault = "RESTAURANT"
        else:
            fault = "RESTAURANT"  # Default for quality issues

    elif claim_reason_code == "MISSING":
        if any(keyword in incident_notes for keyword in 
               ["FORGOTTEN BY RESTAURANT", "MISSING 1 ITEM", "MIXED UP PREPARATION"]):
            fault = "RESTAURANT"
        elif any(keyword in incident_notes for keyword in 
                ["WRONG ORDER DELIVERED", "DROPPED ORDER AT WRONG DOOR", "WRONG ADDRESS"]):
            fault = "DELIVERY"
        else:
            fault = "DELIVERY"  # Default for missing items
    
    logger.info(f"✅ Fault determined: {fault}")
    log_audit_trail("N/A", order_id, "FAULT_DETERMINATION", 
                   outcome=f"{claim_reason_code} -> {fault}")
    
    return fault

def check_refund_eligibility(reason: str, delivery_method: str, 
                            fault_type: Optional[str] = None) -> Dict[str, Any]:
    """
    Checks the REFUND_POLICY_MATRIX for exact refund action and eligibility.
    Returns: {"eligible": bool, "action": str}
    """
    reason_upper = reason.strip().upper()
    delivery_upper = delivery_method.strip().upper()
    
    key = None
    
    if reason_upper in ["QUALITY", "MISSING"] and fault_type:
        key = f"{reason_upper}_{fault_type.upper()}"
    elif reason_upper == "LATE":
        key = "LATE_RUSH" if delivery_upper == "RUSH" else "LATE_STANDARD"
    elif reason_upper == "OTHER":
        key = "OTHER"
    
    policy = REFUND_POLICY_EXCEL.get(key, {"eligible": False, "action": "Policy Not Found"})
    logger.info(f"📋 Policy Check - Key: {key}, Result: {policy}")
    
    return policy

def get_item_cost_and_refund_amount(order_id: str, item_name: str) -> Optional[float]:
    """
    Finds the exact cost of a specific item within an order.
    Uses fuzzy matching to handle minor spelling variations.
    Returns: float (item cost) or None if not found
    """
    if ORDER_DETAILS_DF is None:
        logger.error("❌ ORDER_DETAILS_DF not initialized")
        return None
    
    try:
        # Find the order row
        order_row = ORDER_DETAILS_DF.loc[ORDER_DETAILS_DF['OrderID'] == order_id].iloc[0]
        
        items = [item.strip() for item in order_row['ItemsOrdered'].split('|')]
        costs = [cost.strip() for cost in order_row['ItemCosts'].split('|')]
        
        # Try to find matching item using fuzzy matching
        matched_item = find_item_match(item_name, items)
        
        if matched_item:
            item_index = items.index(matched_item)
            cost = float(costs[item_index])
            logger.info(f"✅ Found cost for '{matched_item}': ${cost}")
            log_audit_trail("N/A", order_id, "ITEM_COST_LOOKUP", amount=cost,
                           outcome=f"Item: {matched_item}")
            return cost
        else:
            logger.warning(f"⚠️  Item '{item_name}' not found in order {order_id}")
            log_audit_trail("N/A", order_id, "ITEM_COST_LOOKUP", 
                           outcome=f"Item not found: {item_name}")
            return None
            
    except Exception as e:
        logger.error(f"❌ Error finding item cost for {item_name} in order {order_id}: {e}")
        return None

def process_refund(amount: float, order_id: str, reason_code: str = "GENERAL") -> str:
    """
    Process a refund and return success message.
    """
    logger.info(f"💰 Processing refund - Order: {order_id}, Amount: ${amount:.2f}, Reason: {reason_code}")
    
    refund_id = f"REF-QB-{order_id}-{int(amount*100)}"
    
    log_audit_trail("N/A", order_id, "REFUND_PROCESSED", amount=amount,
                   outcome="Success", metadata={"refund_id": refund_id, "reason": reason_code})
    
    return f"✅ **Refund Issued!** We've processed a credit of ${amount:.2f} for your order **{order_id}**. You should see the credit within 3 business days. 🛵"

def offer_gold_membership(customer_name: str) -> str:
    """
    Offers customer a free 3-month Gold Membership as retention effort.
    """
    logger.info(f"🌟 Offering Gold Membership to {customer_name}")
    
    log_audit_trail(customer_name, "N/A", "GOLD_MEMBERSHIP_OFFERED", 
                   outcome="3 months free")
    
    return f"We're truly sorry for the trouble, {customer_name}. As an apology for your experience, we've just upgraded you to **QuickBite Gold Membership** for 3 months, free of charge! Enjoy priority delivery and exclusive discounts. 🌟"

# ----------------------------------------------------------------------
# FRAUD DETECTION FUNCTIONS (Enhanced)
# ----------------------------------------------------------------------

def check_yellowlist(customer_name: str) -> Dict[str, Any]:
    """
    Check if customer is on the yellowlist (flagged for suspicious activity).
    Returns: {"on_yellowlist": bool, "reason": str, "date_added": str, "incident_count": int}
    """
    try:
        yellowlist = _load_json_file(YELLOWLIST_FILE)
        
        customer_name_lower = customer_name.strip().lower()
        for entry in yellowlist:
            if entry['customer_name'].lower() == customer_name_lower:
                logger.warning(f"⚠️  Customer {customer_name} found on yellowlist")
                log_audit_trail(customer_name, "N/A", "YELLOWLIST_CHECK", 
                               outcome="Found on yellowlist")
                return {
                    "on_yellowlist": True,
                    "reason": entry.get('reason', 'Unknown'),
                    "date_added": entry.get('date_added', 'Unknown'),
                    "incident_count": entry.get('incident_count', 1)
                }
        
        logger.info(f"✅ Customer {customer_name} not on yellowlist")
        return {"on_yellowlist": False}
    except Exception as e:
        logger.error(f"❌ Error checking yellowlist: {e}")
        return {"on_yellowlist": False, "error": str(e)}

def add_to_yellowlist(customer_name: str, order_id: str, reason: str) -> str:
    """
    Add customer to yellowlist for monitoring.
    Updates incident count if already on list.
    """
    try:
        yellowlist = _load_json_file(YELLOWLIST_FILE)
        
        customer_name_lower = customer_name.strip().lower()
        
        # Check if already exists
        existing = next((e for e in yellowlist if e['customer_name'].lower() == customer_name_lower), None)
        
        if existing:
            existing['incident_count'] += 1
            existing['last_incident'] = datetime.now().isoformat()
            if 'recent_reasons' not in existing:
                existing['recent_reasons'] = []
            existing['recent_reasons'].append({
                "order_id": order_id, 
                "reason": reason, 
                "date": datetime.now().isoformat()
            })
            logger.warning(f"⚠️  Updated yellowlist for {customer_name}. Total incidents: {existing['incident_count']}")
        else:
            yellowlist.append({
                "customer_name": customer_name,
                "date_added": datetime.now().isoformat(),
                "reason": reason,
                "order_id": order_id,
                "incident_count": 1,
                "recent_reasons": [{
                    "order_id": order_id, 
                    "reason": reason, 
                    "date": datetime.now().isoformat()
                }]
            })
            logger.warning(f"⚠️  Added {customer_name} to yellowlist. Reason: {reason}")
        
        _save_json_file(YELLOWLIST_FILE, yellowlist)
        log_audit_trail(customer_name, order_id, "ADDED_TO_YELLOWLIST", 
                       outcome=reason)
        
        return f"Customer {customer_name} added to monitoring list"
    except Exception as e:
        logger.error(f"❌ Error adding to yellowlist: {e}")
        return f"Error: {e}"

def log_fraud_indicator(customer_name: str, order_id: str, indicator_type: str, details: str) -> str:
    """
    Log a fraud indicator for investigation.
    Types: ITEM_MISMATCH, INVALID_PHOTO, PHOTO_MISMATCH, NO_ISSUE_VISIBLE, REPEATED_CLAIMS
    """
    try:
        fraud_log = _load_json_file(FRAUD_LOG_FILE)
        
        fraud_log.append({
            "customer_name": customer_name,
            "order_id": order_id,
            "indicator_type": indicator_type,
            "details": details,
            "timestamp": datetime.now().isoformat()
        })
        
        _save_json_file(FRAUD_LOG_FILE, fraud_log)
        
        logger.warning(f"🚨 Fraud indicator: {customer_name} - {indicator_type}: {details}")
        log_audit_trail(customer_name, order_id, "FRAUD_INDICATOR_LOGGED", 
                       outcome=f"{indicator_type}: {details}")
        
        return "Indicator logged"
    except Exception as e:
        logger.error(f"❌ Error logging fraud indicator: {e}")
        return f"Error: {e}"

def check_refund_history(customer_name: str, order_id: str) -> Dict[str, Any]:
    """
    Check customer's refund history to detect patterns.
    Returns: {"total_refunds": int, "refunds_last_30_days": int, "total_refunded_amount": float, "recent_refunds": list}
    """
    try:
        history = _load_json_file(REFUND_HISTORY_FILE)
        
        customer_name_lower = customer_name.strip().lower()
        customer_refunds = [r for r in history if r['customer_name'].lower() == customer_name_lower]
        
        # Count refunds in last 30 days
        thirty_days_ago = datetime.now() - timedelta(days=30)
        recent_refunds = [
            r for r in customer_refunds 
            if datetime.fromisoformat(r['timestamp']) > thirty_days_ago
        ]
        
        result = {
            "total_refunds": len(customer_refunds),
            "refunds_last_30_days": len(recent_refunds),
            "total_refunded_amount": sum(r['amount'] for r in customer_refunds),
            "recent_refunds": recent_refunds[-5:]  # Last 5 refunds
        }
        
        logger.info(f"📊 Refund history for {customer_name}: {result['refunds_last_30_days']} refunds in last 30 days")
        log_audit_trail(customer_name, order_id, "REFUND_HISTORY_CHECK", 
                       outcome=f"{result['refunds_last_30_days']} in last 30 days")
        
        return result
    except Exception as e:
        logger.error(f"❌ Error checking refund history: {e}")
        return {"total_refunds": 0, "refunds_last_30_days": 0, "total_refunded_amount": 0.0, "recent_refunds": []}

def update_refund_history(customer_name: str, order_id: str, amount: float, reason_code: str) -> str:
    """
    Update refund history after processing a refund.
    """
    try:
        history = _load_json_file(REFUND_HISTORY_FILE)
        
        history.append({
            "customer_name": customer_name,
            "order_id": order_id,
            "amount": amount,
            "reason_code": reason_code,
            "timestamp": datetime.now().isoformat()
        })
        
        _save_json_file(REFUND_HISTORY_FILE, history)
        
        logger.info(f"📝 Refund history updated for {customer_name}: ${amount} for order {order_id}")
        
        return "Refund history updated"
    except Exception as e:
        logger.error(f"❌ Error updating refund history: {e}")
        return f"Error: {e}"

def assess_fraud_risk(customer_name: str, order_id: str) -> Dict[str, Any]:
    """
    Assess fraud risk based on multiple factors.
    Returns: {"risk_level": str, "risk_score": int, "indicators": list, "recommendation": str}
    """
    try:
        fraud_log = _load_json_file(FRAUD_LOG_FILE)
        
        customer_name_lower = customer_name.strip().lower()
        
        # Count fraud indicators in current interaction (last 10 minutes)
        ten_minutes_ago = datetime.now() - timedelta(minutes=10)
        current_interaction_indicators = [
            log for log in fraud_log 
            if log['customer_name'].lower() == customer_name_lower 
            and datetime.fromisoformat(log['timestamp']) > ten_minutes_ago
        ]
        
        # Check yellowlist status
        yellowlist_check = check_yellowlist(customer_name)
        on_yellowlist = yellowlist_check.get("on_yellowlist", False)
        
        # Check refund history
        refund_history = check_refund_history(customer_name, order_id)
        refund_count = refund_history.get("refunds_last_30_days", 0)
        
        # Collect all indicators
        indicators = []
        if on_yellowlist:
            indicators.append("YELLOWLIST")
        if refund_count >= MAX_REFUNDS_30_DAYS:
            indicators.append("REPEATED_CLAIMS")
        
        # Add specific fraud indicators from current interaction
        indicator_types = set([log['indicator_type'] for log in current_interaction_indicators])
        indicators.extend(indicator_types)
        
        # Calculate risk score
        risk_score = 0
        if on_yellowlist:
            risk_score += 20
        if refund_count >= 5:
            risk_score += 30
        elif refund_count >= MAX_REFUNDS_30_DAYS:
            risk_score += 20
        
        risk_score += len(current_interaction_indicators) * 15
        
        # Determine risk level and recommendation
        if risk_score >= FRAUD_THRESHOLD_HIGH:
            risk_level = "HIGH"
            recommendation = "ESCALATE"
        elif risk_score >= FRAUD_THRESHOLD_MEDIUM:
            risk_level = "MEDIUM"
            recommendation = "APPROVE_WITH_WARNING"
        else:
            risk_level = "LOW"
            recommendation = "APPROVE"
        
        result = {
            "risk_level": risk_level,
            "risk_score": risk_score,
            "indicators": indicators,
            "refund_count_last_30_days": refund_count,
            "recommendation": recommendation
        }
        
        logger.info(f"🎯 Fraud risk for {customer_name}: {risk_level} (score: {risk_score})")
        log_audit_trail(customer_name, order_id, "FRAUD_RISK_ASSESSED", 
                       outcome=f"{risk_level} - Score: {risk_score}",
                       metadata=result)
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Error assessing fraud risk: {e}")
        return {
            "risk_level": "LOW",
            "risk_score": 0,
            "indicators": [],
            "refund_count_last_30_days": 0,
            "recommendation": "APPROVE"
        }

def log_fraud_escalation(customer_name: str, order_id: str, fraud_indicators: List[str]) -> str:
    """
    Log when a case is escalated due to fraud concerns.
    """
    try:
        details = f"Escalated to Tier 2. Indicators: {', '.join(fraud_indicators)}"
        log_fraud_indicator(customer_name, order_id, "ESCALATION", details)
        
        # Add to yellowlist if not already there
        add_to_yellowlist(customer_name, order_id, f"Fraud escalation: {', '.join(fraud_indicators)}")
        
        logger.warning(f"🚨 Fraud escalation: {customer_name} on order {order_id}")
        log_audit_trail(customer_name, order_id, "FRAUD_ESCALATION", 
                       outcome=f"Escalated - {len(fraud_indicators)} indicators")
        
        return "Escalation logged"
    except Exception as e:
        logger.error(f"❌ Error logging fraud escalation: {e}")
        return f"Error: {e}"

def add_to_monitoring_list(customer_name: str, order_id: str, risk_type: str) -> str:
    """
    Add customer to monitoring list for medium-risk cases.
    """
    try:
        monitoring_list = _load_json_file(MONITORING_LIST_FILE)
        
        customer_name_lower = customer_name.strip().lower()
        
        # Check if already on monitoring list
        existing = next((e for e in monitoring_list if e['customer_name'].lower() == customer_name_lower), None)
        
        if existing:
            existing['watch_count'] += 1
            existing['last_flagged'] = datetime.now().isoformat()
            if 'recent_flags' not in existing:
                existing['recent_flags'] = []
            existing['recent_flags'].append({
                "order_id": order_id,
                "risk_type": risk_type,
                "date": datetime.now().isoformat()
            })
        else:
            monitoring_list.append({
                "customer_name": customer_name,
                "date_added": datetime.now().isoformat(),
                "order_id": order_id,
                "risk_type": risk_type,
                "watch_count": 1,
                "recent_flags": [{
                    "order_id": order_id,
                    "risk_type": risk_type,
                    "date": datetime.now().isoformat()
                }]
            })
        
        _save_json_file(MONITORING_LIST_FILE, monitoring_list)
        
        logger.info(f"👁️  Added {customer_name} to monitoring list: {risk_type}")
        log_audit_trail(customer_name, order_id, "ADDED_TO_MONITORING", 
                       outcome=risk_type)
        
        return f"Customer added to monitoring list"
    except Exception as e:
        logger.error(f"❌ Error adding to monitoring list: {e}")
        return f"Error: {e}"

def analyze_photo(uploaded_image: Any, item_name: str, order_items: List[str]) -> Dict[str, Any]:
    """
    Analyze uploaded photo to verify it's valid food and matches the claim.
    
    NOTE: This is a PLACEHOLDER function for demonstration.
    
    In production, integrate with an image recognition API:
    - Google Cloud Vision API (https://cloud.google.com/vision)
    - AWS Rekognition (https://aws.amazon.com/rekognition/)
    - Azure Computer Vision (https://azure.microsoft.com/en-us/services/cognitive-services/computer-vision/)
    - Clarifai (https://www.clarifai.com/)
    
    Example integration with Google Cloud Vision:
    ```python
    from google.cloud import vision
    import io
    
    client = vision.ImageAnnotatorClient()
    
    # Read image file
    with io.open(image_path, 'rb') as image_file:
        content = image_file.read()
    
    image = vision.Image(content=content)
    
    # Detect labels (objects in image)
    response = client.label_detection(image=image)
    labels = response.label_annotations
    
    # Detect text in image
    text_response = client.text_detection(image=image)
    texts = text_response.text_annotations
    
    # Check for food-related labels
    food_labels = [label.description.lower() for label in labels 
                   if label.score > 0.7]
    ```
    
    Args:
        uploaded_image: The image file/data to analyze
        item_name: The item customer claims to have issue with
        order_items: List of all items in the order
    
    Returns:
        Dict with analysis results
    """
    logger.info(f"📸 Photo analysis requested for item: {item_name}")
    logger.warning("⚠️  Using PLACEHOLDER photo analysis - integrate actual API for production")
    
    # PLACEHOLDER RESPONSE - Replace with actual API integration
    # This simulates what a real API would return
    
    result = {
        "is_food": True,  # Would be determined by image recognition
        "matches_claimed_item": True,  # Would be determined by comparing labels to item_name
        "issue_visible": True,  # Would be determined by detecting quality issues
        "confidence": 0.85,  # Confidence score from API (0.0-1.0)
        "detected_items": [item_name.lower()],  # Items detected in image
        "detected_issues": ["quality_issue"],  # Issues detected (burnt, cold, spilled, etc.)
        "api_status": "PLACEHOLDER",
        "note": "This is a simulated response. Integrate with actual image recognition API in production."
    }
    
    # Log the analysis attempt
    log_audit_trail("N/A", "N/A", "PHOTO_ANALYSIS", 
                   outcome="Placeholder analysis",
                   metadata={"item": item_name, "result": result})
    
    return result

# ----------------------------------------------------------------------
# HELPER FUNCTIONS FOR TESTING & DEBUGGING
# ----------------------------------------------------------------------

def get_system_status() -> Dict[str, Any]:
    """
    Get system status for debugging and monitoring.
    Returns information about loaded data and fraud tracking files.
    """
    try:
        status = {
            "data_loaded": ORDER_DETAILS_DF is not None,
            "total_orders": len(ORDER_DETAILS_DF) if ORDER_DETAILS_DF is not None else 0,
            "total_customers": ORDER_DETAILS_DF.index.nunique() if ORDER_DETAILS_DF is not None else 0,
            "fraud_tracking_enabled": FRAUD_DATA_DIR.exists(),
            "tracking_files": {
                "yellowlist": YELLOWLIST_FILE.exists(),
                "fraud_log": FRAUD_LOG_FILE.exists(),
                "refund_history": REFUND_HISTORY_FILE.exists(),
                "monitoring_list": MONITORING_LIST_FILE.exists(),
                "audit_log": AUDIT_LOG_FILE.exists()
            }
        }
        
        # Count records in each tracking file
        if status["fraud_tracking_enabled"]:
            status["tracking_counts"] = {
                "yellowlist_entries": len(_load_json_file(YELLOWLIST_FILE)),
                "fraud_indicators": len(_load_json_file(FRAUD_LOG_FILE)),
                "refund_history": len(_load_json_file(REFUND_HISTORY_FILE)),
                "monitoring_list": len(_load_json_file(MONITORING_LIST_FILE)),
                "audit_entries": len(_load_json_file(AUDIT_LOG_FILE))
            }
        
        logger.info(f"✅ System status check: {status}")
        return status
        
    except Exception as e:
        logger.error(f"❌ Error getting system status: {e}")
        return {"error": str(e)}

def reset_fraud_tracking() -> str:
    """
    Reset all fraud tracking files (for testing purposes).
    WARNING: This will delete all fraud tracking data!
    """
    try:
        for file_path in [YELLOWLIST_FILE, FRAUD_LOG_FILE, REFUND_HISTORY_FILE, 
                         MONITORING_LIST_FILE, AUDIT_LOG_FILE]:
            if file_path.exists():
                _save_json_file(file_path, [])
                logger.info(f"🔄 Reset {file_path.name}")
        
        logger.warning("⚠️  All fraud tracking data has been reset")
        return "All fraud tracking files have been reset"
    except Exception as e:
        logger.error(f"❌ Error resetting fraud tracking: {e}")
        return f"Error: {e}"

def validate_item_in_order(customer_name: str, order_id: str, item_name: str) -> Dict[str, Any]:
    """
    Validate if an item exists in a specific order (with fuzzy matching).
    Useful for testing and validation.
    
    Returns:
        {
            "valid": bool,
            "matched_item": str or None,
            "all_items": list,
            "exact_match": bool,
            "fuzzy_match": bool
        }
    """
    try:
        if ORDER_DETAILS_DF is None:
            return {"valid": False, "error": "Data not loaded"}
        
        # Get the order
        order_row = ORDER_DETAILS_DF.loc[ORDER_DETAILS_DF['OrderID'] == order_id].iloc[0]
        items = [item.strip() for item in order_row['ItemsOrdered'].split('|')]
        
        # Try exact match first
        item_name_lower = item_name.strip().lower()
        exact_match = any(item.lower() == item_name_lower for item in items)
        
        # Try fuzzy match
        matched_item = find_item_match(item_name, items)
        
        result = {
            "valid": matched_item is not None,
            "matched_item": matched_item,
            "all_items": items,
            "exact_match": exact_match,
            "fuzzy_match": matched_item is not None and not exact_match
        }
        
        logger.info(f"🔍 Item validation: {item_name} -> {result['valid']}")
        return result
        
    except Exception as e:
        logger.error(f"❌ Error validating item: {e}")
        return {"valid": False, "error": str(e)}

# ----------------------------------------------------------------------
# MODULE INITIALIZATION CHECK
# ----------------------------------------------------------------------

def _verify_initialization():
    """Verify all components initialized correctly."""
    issues = []
    
    if ORDER_DETAILS_DF is None:
        issues.append("ORDER_DETAILS_DF not loaded")
    if DELIVERY_STATUS_DF is None:
        issues.append("DELIVERY_STATUS_DF not loaded")
    if not FRAUD_DATA_DIR.exists():
        issues.append("Fraud tracking directory not created")
    
    if issues:
        logger.error(f"❌ Initialization issues: {', '.join(issues)}")
        raise RuntimeError(f"System initialization failed: {', '.join(issues)}")
    else:
        logger.info("✅ All systems initialized successfully")

# Verify initialization on module load
try:
    _verify_initialization()
except Exception as e:
    logger.critical(f"🚨 CRITICAL: Module initialization failed - {e}")
    # Re-raise to prevent agent from loading with broken state
    raise

# ----------------------------------------------------------------------
# EXPORT ALL TOOL FUNCTIONS
# ----------------------------------------------------------------------

__all__ = [
    # Core refund functions
    'get_purchase_history',
    'determine_fault',
    'check_refund_eligibility',
    'get_item_cost_and_refund_amount',
    'process_refund',
    'offer_gold_membership',
    
    # Fraud detection functions
    'check_yellowlist',
    'add_to_yellowlist',
    'log_fraud_indicator',
    'check_refund_history',
    'update_refund_history',
    'assess_fraud_risk',
    'log_fraud_escalation',
    'add_to_monitoring_list',
    'analyze_photo',
    
    # Utility functions
    'find_item_match',
    'log_audit_trail',
    'get_system_status',
    'reset_fraud_tracking',
    'validate_item_in_order'
]

logger.info(f"📦 tools.py loaded successfully - {len(__all__)} functions available")