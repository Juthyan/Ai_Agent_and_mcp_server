# agent.py (QuickBite Refund Agent - UPDATED WITH FRAUD DETECTION)
"""
Single Agent Refund System for QuickBite Delivery
- Includes fraud detection, photo verification, and yellowlist management
- Uses all tools required for itemized refund, fault detection, and retention
"""
import logging
from typing import List, Dict, Any, Optional
from google.adk.agents import Agent

# Import ALL necessary tools including fraud detection
from tools.tools import (
    get_purchase_history, 
    determine_fault, 
    check_refund_eligibility, 
    process_refund, 
    get_item_cost_and_refund_amount,
    offer_gold_membership,
    # Fraud detection tools
    check_yellowlist,
    add_to_yellowlist,
    log_fraud_indicator,
    check_refund_history,
    update_refund_history,
    assess_fraud_risk,
    log_fraud_escalation,
    add_to_monitoring_list,
    analyze_photo,
    # Utility tools (optional but helpful for debugging)
    get_system_status,
    validate_item_in_order
)
from tools.prompts import single_agent_prompt

logger = logging.getLogger(__name__)

GEMINI_MODEL = "gemini-2.5-flash"

root_agent = Agent(
    model=GEMINI_MODEL,
    name="QuickBiteRefundAgent",
    description="Multi-step single agent for QuickBite with fault determination, itemized refunds, fraud detection, and retention features.",
    instruction=single_agent_prompt, 
    tools=[
        # Original tools
        get_purchase_history, 
        determine_fault,
        check_refund_eligibility, 
        process_refund, 
        get_item_cost_and_refund_amount, 
        offer_gold_membership,
        # Fraud detection tools
        check_yellowlist,
        add_to_yellowlist,
        log_fraud_indicator,
        check_refund_history,
        update_refund_history,
        assess_fraud_risk,
        log_fraud_escalation,
        add_to_monitoring_list,
        analyze_photo,
        # Utility tools
        get_system_status,
        validate_item_in_order
    ],
)

logger.info(f"Initialized {root_agent.name} with {len(root_agent.tools)} tools including fraud detection")