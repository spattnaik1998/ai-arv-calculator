"""
Integrated ARV Calculator & Deal Analyzer Pipeline
Combines address verification, ARV calculation, and deal analysis in one workflow
"""

import streamlit as st
import os
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, TypedDict, Annotated
import operator
import time
import re

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# LangGraph and LangChain imports
try:
    from langgraph.graph import StateGraph, END
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    from langchain_core.tools import tool
    from pydantic import BaseModel, Field
except ImportError as e:
    st.error(f"⚠️ Required packages not installed: {e}")
    st.stop()

# Configure Streamlit
st.set_page_config(
    page_title="Integrated Real Estate Analyzer",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2e8b57;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #2e8b57;
        padding-bottom: 0.5rem;
    }
    .step-indicator {
        background: linear-gradient(90deg, #1f77b4, #2e8b57);
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
        font-weight: bold;
        margin: 1rem 0;
    }
    .verification-status {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        font-weight: bold;
    }
    .verified {
        background-color: #d1edff;
        border: 2px solid #0066cc;
        color: #003d7a;
    }
    .verification-failed {
        background-color: #ffe6e6;
        border: 2px solid #cc0000;
        color: #7a0000;
    }
    .deal-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    .warning-card {
        background-color: #fff3cd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    .error-card {
        background-color: #f8d7da;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #dc3545;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Session State Management
if 'current_step' not in st.session_state:
    st.session_state.current_step = 1
if 'arv_result' not in st.session_state:
    st.session_state.arv_result = None
if 'property_data' not in st.session_state:
    st.session_state.property_data = None
if 'verified_address' not in st.session_state:
    st.session_state.verified_address = None

# Property Verification Result Model
class PropertyVerificationResult(BaseModel):
    """Result of property verification"""
    is_valid: bool = Field(description="Whether address is valid")
    confidence_score: float = Field(description="Verification confidence (0-1)")
    verified_address: Optional[str] = Field(default=None, description="Standardized address")
    warnings: List[str] = Field(default_factory=list, description="Verification warnings")
    errors: List[str] = Field(default_factory=list, description="Verification errors")
    data_sources: List[str] = Field(default_factory=list, description="Sources used for verification")

# Property Info Model for ARV
class PropertyInfo(BaseModel):
    """Property information for ARV calculation"""
    sold_date: str = Field(description="Sold date")
    address: str = Field(description="Property address")
    city: str = Field(description="City")
    bedrooms: int = Field(description="Number of bedrooms")
    bathrooms: float = Field(description="Number of bathrooms")
    square_feet: int = Field(description="Square footage")
    lot_size: int = Field(description="Lot size in square feet")
    year_built: int = Field(description="Year built")
    price_per_sqft: Optional[float] = Field(default=None, description="Price per square feet")
    verification_result: Optional[PropertyVerificationResult] = Field(default=None)

# Deal Analysis Models
class RehabScenario(BaseModel):
    """Renovation scenario for deal analysis"""
    scenario_name: str = Field(description="Name of the scenario")
    total_cost: float = Field(description="Total renovation cost")
    timeline_months: int = Field(description="Timeline in months")
    scope_description: str = Field(description="Description of work")
    renovation_quality: str = Field(description="Quality level: basic, mid-grade, high-end, luxury")

class DealAnalysis(BaseModel):
    """Complete deal analysis result"""
    scenario_name: str
    arv_estimate: float
    purchase_price: float
    renovation_cost: float
    holding_costs: float
    selling_costs: float
    total_costs: float
    net_profit: float
    roi: float
    profit_margin: float
    annualized_return: float
    deal_grade: str
    risk_level: str
    recommendation: str

# Web Search Tool (same as before)
@tool
def web_search_multi_api(query: str) -> str:
    """Search using multiple APIs with no hardcoded fallbacks"""
    
    serper_key = os.getenv("SERPER_API_KEY")
    tavily_key = os.getenv("TAVILY_API_KEY")
    
    if serper_key:
        result = _search_serper(query, serper_key)
        if result.get("success"):
            return json.dumps(result)
    
    if tavily_key:
        result = _search_tavily(query, tavily_key)
        if result.get("success"):
            return json.dumps(result)
    
    return json.dumps({
        "query": query,
        "success": False,
        "error": "No search APIs available or all failed",
        "results": []
    })

def _search_serper(query: str, api_key: str) -> Dict:
    """Search using Serper"""
    try:
        response = requests.post(
            "https://google.serper.dev/search",
            json={"q": query, "num": 10, "gl": "us", "hl": "en"},
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            timeout=15
        )
        
        if response.status_code == 200:
            data = response.json()
            results = []
            
            for item in data.get("organic", [])[:8]:
                results.append({
                    "title": item.get("title", ""),
                    "snippet": item.get("snippet", ""),
                    "link": item.get("link", ""),
                    "source": "serper"
                })
            
            return {
                "query": query,
                "success": True,
                "api_used": "serper",
                "results": results
            }
    except Exception as e:
        st.warning(f"Serper API error: {e}")
    
    return {"success": False}

def _search_tavily(query: str, api_key: str) -> Dict:
    """Search using Tavily"""
    try:
        response = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": 8
            },
            timeout=15
        )
        
        if response.status_code == 200:
            data = response.json()
            results = []
            
            for item in data.get("results", []):
                results.append({
                    "title": item.get("title", ""),
                    "snippet": item.get("content", ""),
                    "link": item.get("url", ""),
                    "source": "tavily"
                })
            
            return {
                "query": query,
                "success": True,
                "api_used": "tavily",
                "results": results
            }
    except Exception as e:
        st.warning(f"Tavily API error: {e}")
    
    return {"success": False}

# Property Verification Agent (same as before)
class PropertyVerificationAgent:
    """MANDATORY address verification using Google Maps Geocoding API"""
    
    def __init__(self):
        self.google_key = os.getenv("GOOGLE_MAPS_API_KEY")
    
    def verify_property(self, property_info) -> PropertyVerificationResult:
        """Verify address using Google Maps Geocoding - MANDATORY VERIFICATION"""
        
        st.info("🔍 Verifying address using geolocation...")
        
        if not self.google_key:
            st.error("❌ Google Maps API key is required for address verification")
            return PropertyVerificationResult(
                is_valid=False,
                confidence_score=0.0,
                errors=["Google Maps API key not available - verification cannot proceed"],
                data_sources=["Google Maps API Required"]
            )
        
        try:
            address_variations = [
                f"{property_info.address}, {property_info.city}",
                f"{property_info.address} {property_info.city}",
                f"{property_info.address}, {property_info.city}, USA"
            ]
            
            best_result = None
            best_confidence = 0.0
            
            for address_variant in address_variations:
                try:
                    url = "https://maps.googleapis.com/maps/api/geocode/json"
                    params = {
                        "address": address_variant,
                        "key": self.google_key
                    }
                    
                    response = requests.get(url, params=params, timeout=10)
                    
                    if response.status_code == 200:
                        data = response.json()
                        status = data.get("status")
                        
                        if status == "OK" and data.get("results"):
                            result = data["results"][0]
                            formatted_address = result.get("formatted_address", "")
                            location_type = result["geometry"].get("location_type", "")
                            coordinates = result["geometry"]["location"]
                            
                            confidence = self._calculate_confidence_from_location_type(location_type)
                            similarity = self._calculate_address_similarity(
                                property_info.address, formatted_address
                            )
                            
                            final_confidence = (confidence * 0.7) + (similarity * 0.3)
                            
                            if final_confidence > best_confidence:
                                best_confidence = final_confidence
                                best_result = {
                                    "formatted_address": formatted_address,
                                    "coordinates": coordinates,
                                    "location_type": location_type,
                                    "confidence": final_confidence,
                                    "similarity": similarity
                                }
                        
                        elif status == "ZERO_RESULTS":
                            continue
                            
                        elif status in ["REQUEST_DENIED", "INVALID_REQUEST", "OVER_QUERY_LIMIT"]:
                            error_msg = data.get("error_message", status)
                            st.error(f"❌ Google Maps API error: {error_msg}")
                            return PropertyVerificationResult(
                                is_valid=False,
                                confidence_score=0.0,
                                errors=[f"Google Maps API error: {error_msg}"],
                                data_sources=["Google Maps Geocoding API"]
                            )
                
                except Exception as e:
                    st.warning(f"Geocoding attempt failed: {e}")
                    continue
                
                time.sleep(0.2)
            
            if best_result:
                return self._create_verification_result(best_result, property_info)
            else:
                return PropertyVerificationResult(
                    is_valid=False,
                    confidence_score=0.0,
                    errors=["Address not found in any geocoding attempt"],
                    data_sources=["Google Maps Geocoding API"]
                )
                
        except Exception as e:
            st.error(f"❌ Address verification error: {e}")
            return PropertyVerificationResult(
                is_valid=False,
                confidence_score=0.0,
                errors=[f"Address verification failed: {e}"],
                data_sources=["Google Maps Geocoding API"]
            )
    
    def _calculate_confidence_from_location_type(self, location_type: str) -> float:
        """Calculate confidence based on Google's location type"""
        location_confidence = {
            "ROOFTOP": 1.0,
            "RANGE_INTERPOLATED": 0.8,
            "GEOMETRIC_CENTER": 0.6,
            "APPROXIMATE": 0.4
        }
        return location_confidence.get(location_type, 0.3)
    
    def _calculate_address_similarity(self, input_address: str, formatted_address: str) -> float:
        """Calculate similarity between input and geocoded address"""
        
        if not input_address or not formatted_address:
            return 0.0
        
        input_clean = re.sub(r'[^\w\s]', ' ', input_address.lower()).strip()
        formatted_clean = re.sub(r'[^\w\s]', ' ', formatted_address.lower()).strip()
        
        input_number = re.search(r'\b\d+\b', input_clean)
        formatted_number = re.search(r'\b\d+\b', formatted_clean)
        
        number_match = 0.0
        if input_number and formatted_number:
            if input_number.group() == formatted_number.group():
                number_match = 1.0
            else:
                return 0.2
        
        input_words = set(input_clean.split())
        formatted_words = set(formatted_clean.split())
        
        common_words = {'st', 'street', 'ave', 'avenue', 'rd', 'road', 'dr', 'drive', 
                       'ln', 'lane', 'blvd', 'boulevard', 'ct', 'court', 'way', 'pl', 'place'}
        
        input_words = {w for w in input_words if not w.isdigit() and w not in common_words}
        formatted_words = {w for w in formatted_words if not w.isdigit() and w not in common_words}
        
        if not input_words:
            return number_match * 0.7
        
        intersection = input_words.intersection(formatted_words)
        word_similarity = len(intersection) / len(input_words) if input_words else 0.0
        
        return (number_match * 0.4) + (word_similarity * 0.6)
    
    def _create_verification_result(self, geocoding_result: Dict, property_info) -> PropertyVerificationResult:
        """Create verification result from geocoding data"""
        
        formatted_address = geocoding_result["formatted_address"]
        location_type = geocoding_result["location_type"]
        confidence = geocoding_result["confidence"]
        similarity = geocoding_result["similarity"]
        
        warnings = []
        
        if location_type == "APPROXIMATE":
            warnings.append("Only approximate location found - address may not be exact")
        elif location_type == "GEOMETRIC_CENTER":
            warnings.append("Address resolved to street/area center - may not be exact building")
        elif location_type == "RANGE_INTERPOLATED":
            warnings.append("Address interpolated from range - exact location estimated")
        
        if similarity < 0.7:
            warnings.append(f"Address format differs from standard format (similarity: {similarity:.0%})")
        
        is_valid = confidence >= 0.5 and similarity >= 0.4
        
        return PropertyVerificationResult(
            is_valid=is_valid,
            confidence_score=confidence,
            verified_address=formatted_address,
            warnings=warnings,
            data_sources=["Google Maps Geocoding API"]
        )

# Simplified ARV Calculator (uses research from first program)
class ARVCalculator:
    """Simplified ARV calculator that uses basic market data"""
    
    def calculate_arv(self, property_info: PropertyInfo, base_psf: float = None) -> Dict[str, Any]:
        """Calculate ARV based on property information"""
        
        st.info("💰 Calculating ARV...")
        
        # Use provided base PSF or calculate from market data
        if not base_psf:
            base_psf = self._estimate_base_psf(property_info)
        
        # Calculate adjustments
        adjustments = self._calculate_adjustments(property_info)
        
        # Apply adjustments
        final_psf = base_psf
        for adj_name, adj_value in adjustments.items():
            final_psf *= adj_value
        
        arv_estimate = final_psf * property_info.square_feet
        
        # Calculate range (±10%)
        arv_low = arv_estimate * 0.9
        arv_high = arv_estimate * 1.1
        
        # Calculate confidence based on data available
        confidence = 0.7  # Base confidence for simplified calculation
        
        result = {
            "arv_estimate": arv_estimate,
            "arv_low": arv_low,
            "arv_high": arv_high,
            "base_psf": base_psf,
            "final_psf": final_psf,
            "adjustments": adjustments,
            "confidence_score": confidence
        }
        
        st.success(f"✅ ARV calculated: ${arv_estimate:,.0f}")
        
        return result
    
    def _estimate_base_psf(self, property_info: PropertyInfo) -> float:
        """Estimate base price per square foot"""
        
        # Use provided price per sqft if available
        if property_info.price_per_sqft and property_info.price_per_sqft > 0:
            return property_info.price_per_sqft
        
        # Simple market estimation based on property characteristics
        # This would normally come from the research agent
        
        # Base estimates by property age and location
        current_year = datetime.now().year
        property_age = current_year - property_info.year_built
        
        if property_age <= 10:
            base_psf = 250
        elif property_age <= 30:
            base_psf = 220
        elif property_age <= 50:
            base_psf = 200
        else:
            base_psf = 180
        
        # Adjust based on size (larger homes typically have lower PSF)
        if property_info.square_feet > 3000:
            base_psf *= 0.9
        elif property_info.square_feet < 1500:
            base_psf *= 1.1
        
        st.warning(f"⚠️ Using estimated base price: ${base_psf:.0f}/sqft")
        st.info("💡 For more accurate ARV, consider integrating with market research")
        
        return base_psf
    
    def _calculate_adjustments(self, property_info: PropertyInfo) -> Dict[str, float]:
        """Calculate adjustment factors"""
        
        adjustments = {}
        
        # Age adjustment
        current_year = datetime.now().year
        property_age = current_year - property_info.year_built
        
        if property_age <= 2:
            adjustments["age"] = 1.08
        elif property_age <= 10:
            adjustments["age"] = 1.03
        elif property_age <= 30:
            adjustments["age"] = 1.0
        elif property_age <= 50:
            adjustments["age"] = 0.97
        else:
            adjustments["age"] = 0.94
        
        # Size adjustment
        if property_info.square_feet > 3000:
            adjustments["size"] = 1.02
        elif property_info.square_feet < 1200:
            adjustments["size"] = 0.98
        else:
            adjustments["size"] = 1.0
        
        # Bedroom/bathroom ratio
        bed_bath_ratio = property_info.bedrooms / property_info.bathrooms
        if bed_bath_ratio < 1.5:
            adjustments["bed_bath_ratio"] = 1.02
        elif bed_bath_ratio > 2.5:
            adjustments["bed_bath_ratio"] = 0.98
        else:
            adjustments["bed_bath_ratio"] = 1.0
        
        # Lot size adjustment
        if property_info.lot_size and property_info.lot_size > 0:
            typical_lot = 8000
            lot_ratio = property_info.lot_size / typical_lot
            
            if lot_ratio > 1.5:
                adjustments["lot_size"] = 1.05
            elif lot_ratio > 1.2:
                adjustments["lot_size"] = 1.02
            elif lot_ratio < 0.5:
                adjustments["lot_size"] = 0.96
            else:
                adjustments["lot_size"] = 1.0
        else:
            adjustments["lot_size"] = 1.0
        
        return adjustments

# Deal Analyzer
class DealAnalyzer:
    """Analyzes deal profitability based on ARV and scenarios"""
    
    def analyze_deals(self, arv_result: Dict, property_data: Dict, rehab_scenarios: List[RehabScenario]) -> List[DealAnalysis]:
        """Analyze all rehab scenarios"""
        
        st.info("📊 Analyzing deal scenarios...")
        
        deal_analyses = []
        
        for scenario in rehab_scenarios:
            analysis = self._analyze_single_deal(arv_result, property_data, scenario)
            deal_analyses.append(analysis)
        
        return deal_analyses
    
    def _analyze_single_deal(self, arv_result: Dict, property_data: Dict, scenario: RehabScenario) -> DealAnalysis:
        """Analyze a single deal scenario"""
        
        # Basic costs
        purchase_price = property_data["purchase_price"]
        renovation_cost = scenario.total_cost
        
        # Calculate holding costs
        holding_costs = self._calculate_holding_costs(property_data, scenario.timeline_months)
        
        # Calculate selling costs
        selling_costs = self._calculate_selling_costs(arv_result["arv_estimate"], property_data)
        
        # Total costs
        total_costs = purchase_price + renovation_cost + holding_costs + selling_costs
        
        # Net profit
        net_profit = arv_result["arv_estimate"] - total_costs
        
        # ROI calculation
        total_investment = purchase_price + renovation_cost + holding_costs
        roi = (net_profit / total_investment) * 100 if total_investment > 0 else 0
        
        # Profit margin
        profit_margin = (net_profit / arv_result["arv_estimate"]) * 100 if arv_result["arv_estimate"] > 0 else 0
        
        # Annualized return
        annualized_return = (roi / scenario.timeline_months) * 12 if scenario.timeline_months > 0 else 0
        
        # Deal grading
        deal_grade = self._calculate_deal_grade(roi, profit_margin, annualized_return)
        risk_level = self._assess_risk_level(scenario, arv_result["confidence_score"])
        recommendation = self._get_recommendation(deal_grade, risk_level, net_profit)
        
        return DealAnalysis(
            scenario_name=scenario.scenario_name,
            arv_estimate=arv_result["arv_estimate"],
            purchase_price=purchase_price,
            renovation_cost=renovation_cost,
            holding_costs=holding_costs,
            selling_costs=selling_costs,
            total_costs=total_costs,
            net_profit=net_profit,
            roi=roi,
            profit_margin=profit_margin,
            annualized_return=annualized_return,
            deal_grade=deal_grade,
            risk_level=risk_level,
            recommendation=recommendation
        )
    
    def _calculate_holding_costs(self, property_data: Dict, timeline_months: int) -> float:
        """Calculate holding costs during renovation"""
        
        # Monthly costs
        monthly_costs = 0
        
        # Hard money loan interest
        if property_data.get("hard_money_loan", 0) > 0:
            monthly_interest = (property_data["hard_money_loan"] * property_data.get("hard_money_rate", 0.1125)) / 12
            monthly_costs += monthly_interest
        
        # Private loan interest
        if property_data.get("private_loan", 0) > 0:
            monthly_interest = (property_data["private_loan"] * property_data.get("private_loan_rate", 0.075)) / 12
            monthly_costs += monthly_interest
        
        # Property taxes
        monthly_taxes = property_data.get("property_tax_annual", 8000) / 12
        monthly_costs += monthly_taxes
        
        # Insurance
        monthly_insurance = property_data.get("insurance_monthly", 150)
        monthly_costs += monthly_insurance
        
        # Utilities
        monthly_utilities = property_data.get("utilities_monthly", 200)
        monthly_costs += monthly_utilities
        
        # Hard money points (one-time cost)
        points_cost = property_data.get("hard_money_loan", 0) * property_data.get("hard_money_points", 0.0125)
        
        total_holding_costs = (monthly_costs * timeline_months) + points_cost
        
        return total_holding_costs
    
    def _calculate_selling_costs(self, arv: float, property_data: Dict) -> float:
        """Calculate costs associated with selling"""
        
        # Real estate commission
        commission_rate = property_data.get("sales_commission_rate", 0.05)
        commission = arv * commission_rate
        
        # Closing costs (estimated 2% of sale price)
        closing_costs = arv * 0.02
        
        # Marketing and staging (estimated)
        marketing_costs = 3000
        
        return commission + closing_costs + marketing_costs
    
    def _calculate_deal_grade(self, roi: float, profit_margin: float, annualized_return: float) -> str:
        """Calculate deal grade based on metrics"""
        
        score = 0
        
        # ROI scoring
        if roi >= 25:
            score += 3
        elif roi >= 20:
            score += 2
        elif roi >= 15:
            score += 1
        
        # Profit margin scoring
        if profit_margin >= 20:
            score += 3
        elif profit_margin >= 15:
            score += 2
        elif profit_margin >= 10:
            score += 1
        
        # Annualized return scoring
        if annualized_return >= 50:
            score += 3
        elif annualized_return >= 30:
            score += 2
        elif annualized_return >= 20:
            score += 1
        
        # Grade assignment
        if score >= 8:
            return "A+"
        elif score >= 7:
            return "A"
        elif score >= 6:
            return "A-"
        elif score >= 5:
            return "B+"
        elif score >= 4:
            return "B"
        elif score >= 3:
            return "B-"
        elif score >= 2:
            return "C"
        else:
            return "D"
    
    def _assess_risk_level(self, scenario: RehabScenario, arv_confidence: float) -> str:
        """Assess risk level of the deal"""
        
        risk_factors = 0
        
        # Timeline risk
        if scenario.timeline_months > 8:
            risk_factors += 1
        
        # Cost risk
        if scenario.total_cost > 150000:
            risk_factors += 1
        
        # Quality risk
        if scenario.renovation_quality in ["high-end", "luxury"]:
            risk_factors += 1
        
        # ARV confidence risk
        if arv_confidence < 0.7:
            risk_factors += 1
        
        # Scope complexity
        if "complete" in scenario.scope_description.lower() or "full" in scenario.scope_description.lower():
            risk_factors += 1
        
        if risk_factors >= 4:
            return "High"
        elif risk_factors >= 2:
            return "Medium"
        else:
            return "Low"
    
    def _get_recommendation(self, deal_grade: str, risk_level: str, net_profit: float) -> str:
        """Get deal recommendation"""
        
        if net_profit < 20000:
            return "Pass - Insufficient Profit"
        elif deal_grade in ["A+", "A", "A-"] and risk_level in ["Low", "Medium"]:
            return "Strong Buy"
        elif deal_grade in ["B+", "B"] and risk_level == "Low":
            return "Buy"
        elif deal_grade in ["B", "B-"] and risk_level == "Medium":
            return "Consider"
        elif risk_level == "High":
            return "High Risk - Proceed with Caution"
        else:
            return "Pass"

# API Status Checker
def check_api_status():
    """Check status of all APIs"""
    
    apis = {
        "OpenAI": os.getenv("OPENAI_API_KEY"),
        "Google Maps": os.getenv("GOOGLE_MAPS_API_KEY"),
        "Serper": os.getenv("SERPER_API_KEY"),
        "Tavily": os.getenv("TAVILY_API_KEY"),
        "FRED": os.getenv("FRED_API_KEY"),
        "Census": os.getenv("CENSUS_API_KEY"),
        "BLS": os.getenv("BLS_API_KEY")
    }
    
    st.sidebar.markdown("### 🔑 API Status")
    
    # Critical APIs
    st.sidebar.markdown("**Required:**")
    if apis["OpenAI"]:
        st.sidebar.success("✅ OpenAI")
    else:
        st.sidebar.error("❌ OpenAI (Required)")
    
    if apis["Google Maps"]:
        st.sidebar.success("✅ Google Maps (Required)")
    else:
        st.sidebar.error("❌ Google Maps (Required for Address Verification)")
    
    # Web search APIs (at least one needed for research)
    search_available = apis["Serper"] or apis["Tavily"]
    if search_available:
        st.sidebar.success("✅ Web Search APIs")
        if apis["Serper"]:
            st.sidebar.success("  ↳ Serper API")
        if apis["Tavily"]:
            st.sidebar.success("  ↳ Tavily API")
    else:
        st.sidebar.error("❌ Web Search APIs (Serper or Tavily needed)")
    
    # Optional APIs
    st.sidebar.markdown("**Optional:**")
    for api_name in ["FRED", "Census", "BLS"]:
        if apis[api_name]:
            st.sidebar.success(f"✅ {api_name}")
        else:
            st.sidebar.warning(f"⚠️ {api_name}")
    
    # Check if we can operate
    can_operate = apis["OpenAI"] and apis["Google Maps"] and search_available
    
    if not can_operate:
        if not apis["OpenAI"]:
            st.sidebar.error("🚨 OpenAI API required")
        if not apis["Google Maps"]:
            st.sidebar.error("🚨 Google Maps API required for address verification")
        if not search_available:
            st.sidebar.error("🚨 Web Search API required")
    
    return can_operate

def display_step_indicator(current_step: int):
    """Display step indicator"""
    steps = [
        "1️⃣ Property Input & Address Verification",
        "2️⃣ ARV Calculation", 
        "3️⃣ Deal Analysis & Scenarios"
    ]
    
    step_text = f"**Current Step:** {steps[current_step - 1]}"
    
    st.markdown(f"""
    <div class="step-indicator">
        {step_text}
    </div>
    """, unsafe_allow_html=True)

def display_verification_results(verification_result: PropertyVerificationResult):
    """Display property verification results"""
    
    if verification_result.is_valid:
        st.markdown(f"""
        <div class="verification-status verified">
            🔍 <strong>ADDRESS VERIFIED</strong><br>
            Confidence: {verification_result.confidence_score:.0%}<br>
            Status: Address found and validated
        </div>
        """, unsafe_allow_html=True)
        
        if verification_result.verified_address:
            st.info(f"📍 Standardized Address: {verification_result.verified_address}")
    
    else:
        st.markdown(f"""
        <div class="verification-status verification-failed">
            ❌ <strong>ADDRESS VERIFICATION FAILED</strong><br>
            Confidence: {verification_result.confidence_score:.0%}<br>
            Status: Address verification failed - Process cannot continue
        </div>
        """, unsafe_allow_html=True)
    
    # Show warnings and errors
    if verification_result.warnings:
        st.warning("**Warnings:**\n" + "\n".join([f"• {w}" for w in verification_result.warnings]))
    
    if verification_result.errors:
        st.error("**Errors:**\n" + "\n".join([f"• {e}" for e in verification_result.errors]))

def step1_property_input():
    """Step 1: Property input and address verification"""
    
    display_step_indicator(1)
    
    st.markdown('<div class="section-header">📝 Property Information & Address Verification</div>', unsafe_allow_html=True)
    
    with st.form("property_input_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            sold_date = st.date_input(
                "Sold Date",
                value=datetime.now().date(),
                help="Date when property was or will be sold"
            )
            
            address = st.text_input(
                "Property Address",
                placeholder="123 Main Street",
                help="Full street address (will be verified using Google Maps)"
            )
            
            city = st.text_input(
                "City, State",
                placeholder="Boston, MA",
                help="City and state (will be verified using Google Maps)"
            )
            
            square_feet = st.number_input(
                "Square Feet",
                min_value=500,
                max_value=10000,
                value=2000,
                step=50,
                help="Total interior square footage"
            )
        
        with col2:
            bedrooms = st.number_input(
                "Bedrooms",
                min_value=1,
                max_value=10,
                value=3,
                help="Number of bedrooms"
            )
            
            bathrooms = st.number_input(
                "Bathrooms",
                min_value=1.0,
                max_value=10.0,
                value=2.0,
                step=0.5,
                help="Number of bathrooms"
            )
            
            lot_size = st.number_input(
                "Lot Size (sq ft)",
                min_value=1000,
                max_value=100000,
                value=8000,
                step=500,
                help="Lot size in square feet"
            )
            
            year_built = st.number_input(
                "Year Built",
                min_value=1800,
                max_value=datetime.now().year,
                value=1990,
                help="Year property was built"
            )
        
        price_per_sqft = st.number_input(
            "Price per Square Foot (Optional)",
            min_value=0.0,
            value=0.0,
            step=10.0,
            help="If known, helps with base price calculation"
        )
        
        # Submit button
        submit_button = st.form_submit_button(
            "🔍 Verify Address & Proceed to ARV",
            type="primary",
            help="Verify address and proceed to ARV calculation"
        )
    
    if submit_button:
        # Validate inputs
        if not address or not city:
            st.error("❌ Address and City are required fields")
            return
        
        # Create property info
        property_info = PropertyInfo(
            sold_date=str(sold_date),
            address=address,
            city=city,
            bedrooms=bedrooms,
            bathrooms=bathrooms,
            square_feet=square_feet,
            lot_size=lot_size,
            year_built=year_built,
            price_per_sqft=price_per_sqft if price_per_sqft > 0 else None
        )
        
        # Verify address
        with st.spinner("🔍 Verifying address..."):
            verification_agent = PropertyVerificationAgent()
            verification_result = verification_agent.verify_property(property_info)
        
        # Display verification results
        display_verification_results(verification_result)
        
        # Check if verification passed
        if verification_result.is_valid:
            # Store data in session state
            st.session_state.property_data = {
                "property_info": property_info,
                "verification_result": verification_result
            }
            st.session_state.verified_address = verification_result.verified_address
            st.session_state.current_step = 2
            st.rerun()
        else:
            st.error("❌ **ADDRESS VERIFICATION FAILED**")
            st.error("**The process cannot proceed without verified address information.**")
            st.info("💡 **Suggestions:**")
            st.info("• Make sure the street address is complete and correctly spelled")
            st.info("• Include the full city name and state")
            st.info("• Try different address formats")

def step2_arv_calculation():
    """Step 2: ARV calculation"""
    
    display_step_indicator(2)
    
    st.markdown('<div class="section-header">💰 ARV Calculation</div>', unsafe_allow_html=True)
    
    # Display verified property info
    property_info = st.session_state.property_data["property_info"]
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Address", "Verified ✅")
    with col2:
        st.metric("Square Feet", f"{property_info.square_feet:,}")
    with col3:
        st.metric("Bedrooms/Bathrooms", f"{property_info.bedrooms}BR/{property_info.bathrooms}BA")
    with col4:
        st.metric("Year Built", property_info.year_built)
    
    st.info(f"📍 **Verified Address:** {st.session_state.verified_address}")
    
    # ARV Calculation Form
    with st.form("arv_calculation_form"):
        st.markdown("### Manual ARV Input or Calculation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            manual_arv = st.number_input(
                "Manual ARV Override ($)",
                min_value=0,
                value=0,
                step=5000,
                help="Enter ARV if you know it, or leave 0 to calculate"
            )
            
            base_psf_override = st.number_input(
                "Base Price per Sq Ft Override ($)",
                min_value=0.0,
                value=0.0,
                step=10.0,
                help="Override base price per square foot for calculation"
            )
        
        with col2:
            st.markdown("**Calculation Method:**")
            if manual_arv > 0:
                st.success("✅ Using Manual ARV Input")
            else:
                st.info("🔢 Will Calculate ARV Automatically")
            
            if base_psf_override > 0:
                st.info(f"📐 Using Override: ${base_psf_override}/sqft")
            else:
                st.info("📊 Will Estimate Base Price/SqFt")
        
        calculate_button = st.form_submit_button(
            "💰 Calculate ARV & Proceed to Deal Analysis",
            type="primary"
        )
    
    if calculate_button:
        with st.spinner("💰 Calculating ARV..."):
            if manual_arv > 0:
                # Use manual ARV
                arv_result = {
                    "arv_estimate": manual_arv,
                    "arv_low": manual_arv * 0.9,
                    "arv_high": manual_arv * 1.1,
                    "base_psf": manual_arv / property_info.square_feet,
                    "final_psf": manual_arv / property_info.square_feet,
                    "adjustments": {"manual_override": 1.0},
                    "confidence_score": 0.9
                }
                st.success(f"✅ Using Manual ARV: ${manual_arv:,.0f}")
            else:
                # Calculate ARV
                calculator = ARVCalculator()
                arv_result = calculator.calculate_arv(
                    property_info, 
                    base_psf=base_psf_override if base_psf_override > 0 else None
                )
        
        # Display ARV results
        st.markdown("### 📊 ARV Calculation Results")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                "🎯 Estimated ARV",
                f"${arv_result['arv_estimate']:,.0f}",
                help="After Repair Value estimate"
            )
        with col2:
            st.metric(
                "💲 Price per Sq Ft",
                f"${arv_result['final_psf']:.0f}",
                f"Base: ${arv_result['base_psf']:.0f}",
                help="Final price per square foot"
            )
        with col3:
            st.metric(
                "📈 Confidence Level",
                f"{arv_result['confidence_score']:.0%}",
                help="Confidence in ARV estimate"
            )
        
        # ARV Range
        st.info(f"📊 **ARV Range:** ${arv_result['arv_low']:,.0f} - ${arv_result['arv_high']:,.0f}")
        
        # Store ARV result and proceed
        st.session_state.arv_result = arv_result
        st.session_state.current_step = 3
        
        st.success("✅ ARV calculated successfully! Proceeding to deal analysis...")
        time.sleep(1)
        st.rerun()

def step3_deal_analysis():
    """Step 3: Deal analysis and scenarios"""
    
    display_step_indicator(3)
    
    st.markdown('<div class="section-header">📊 Deal Analysis & Investment Scenarios</div>', unsafe_allow_html=True)
    
    # Display ARV summary
    arv_result = st.session_state.arv_result
    st.info(f"🎯 **Calculated ARV:** ${arv_result['arv_estimate']:,.0f}")
    
    # Purchase and financing information
    with st.form("deal_analysis_form"):
        st.markdown("### 💰 Purchase & Financing Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            purchase_price = st.number_input(
                "Purchase Price ($)",
                min_value=0,
                value=595000,
                step=5000,
                help="Property acquisition cost"
            )
            
            closing_costs = st.number_input(
                "Closing Costs ($)",
                min_value=0,
                value=14000,
                step=500,
                help="Purchase closing costs and fees"
            )
            
            hard_money_loan = st.number_input(
                "Hard Money Loan Amount ($)",
                min_value=0,
                value=598000,
                step=5000,
                help="Amount of hard money financing"
            )
            
            hard_money_rate = st.number_input(
                "Hard Money Interest Rate (%)",
                min_value=0.0,
                max_value=25.0,
                value=11.25,
                step=0.25,
                help="Annual interest rate for hard money loan"
            ) / 100
            
            hard_money_points = st.number_input(
                "Hard Money Points (%)",
                min_value=0.0,
                max_value=10.0,
                value=1.25,
                step=0.25,
                help="Upfront points charged by hard money lender"
            ) / 100
        
        with col2:
            private_loan = st.number_input(
                "Private Loan Amount ($)",
                min_value=0,
                value=200000,
                step=5000,
                help="Additional private financing (HELOC, etc.)"
            )
            
            private_loan_rate = st.number_input(
                "Private Loan Interest Rate (%)",
                min_value=0.0,
                max_value=25.0,
                value=7.5,
                step=0.25,
                help="Annual interest rate for private loan"
            ) / 100
            
            property_tax_annual = st.number_input(
                "Annual Property Tax ($)",
                min_value=0,
                value=8000,
                step=250,
                help="Annual property tax amount"
            )
            
            insurance_monthly = st.number_input(
                "Monthly Insurance ($)",
                min_value=0,
                value=150,
                step=25,
                help="Monthly property insurance premium"
            )
            
            utilities_monthly = st.number_input(
                "Monthly Utilities ($)",
                min_value=0,
                value=200,
                step=25,
                help="Monthly utilities during renovation"
            )
        
        sales_commission_rate = st.number_input(
            "Sales Commission Rate (%)",
            min_value=0.0,
            max_value=10.0,
            value=5.0,
            step=0.5,
            help="Real estate agent commission on sale"
        ) / 100
        
        # Renovation Scenarios
        st.markdown("### 🔨 Renovation Scenarios")
        
        # Initialize scenarios if not exists
        if 'scenarios' not in st.session_state:
            st.session_state.scenarios = [
                {
                    "scenario_name": "Light Renovation",
                    "total_cost": 50000,
                    "timeline_months": 3,
                    "scope_description": "Paint, flooring, minor kitchen/bath updates",
                    "renovation_quality": "mid-grade"
                },
                {
                    "scenario_name": "Full Renovation", 
                    "total_cost": 120000,
                    "timeline_months": 6,
                    "scope_description": "Complete kitchen/bath renovation, flooring, paint, fixtures",
                    "renovation_quality": "high-end"
                }
            ]
        
        scenarios = []
        for i, scenario in enumerate(st.session_state.scenarios):
            st.markdown(f"**Scenario {i+1}:**")
            
            col1, col2 = st.columns(2)
            
            with col1:
                scenario_name = st.text_input(
                    "Scenario Name",
                    value=scenario["scenario_name"],
                    key=f"name_{i}"
                )
                
                total_cost = st.number_input(
                    "Total Renovation Cost ($)",
                    min_value=0,
                    value=scenario["total_cost"],
                    step=1000,
                    key=f"cost_{i}"
                )
            
            with col2:
                timeline_months = st.number_input(
                    "Timeline (Months)",
                    min_value=1,
                    max_value=24,
                    value=scenario["timeline_months"],
                    key=f"timeline_{i}"
                )
                
                renovation_quality = st.selectbox(
                    "Renovation Quality",
                    ["basic", "mid-grade", "high-end", "luxury"],
                    index=["basic", "mid-grade", "high-end", "luxury"].index(scenario["renovation_quality"]),
                    key=f"quality_{i}"
                )
            
            scope_description = st.text_area(
                "Scope Description",
                value=scenario["scope_description"],
                key=f"scope_{i}",
                height=60
            )
            
            scenarios.append(RehabScenario(
                scenario_name=scenario_name,
                total_cost=total_cost,
                timeline_months=timeline_months,
                scope_description=scope_description,
                renovation_quality=renovation_quality
            ))
            
            st.markdown("---")
        
        analyze_button = st.form_submit_button(
            "📊 Analyze All Scenarios",
            type="primary"
        )
    
    if analyze_button:
        # Prepare property data for analysis
        property_data = {
            "purchase_price": purchase_price,
            "closing_costs": closing_costs,
            "hard_money_loan": hard_money_loan,
            "hard_money_rate": hard_money_rate,
            "hard_money_points": hard_money_points,
            "private_loan": private_loan,
            "private_loan_rate": private_loan_rate,
            "property_tax_annual": property_tax_annual,
            "insurance_monthly": insurance_monthly,
            "utilities_monthly": utilities_monthly,
            "sales_commission_rate": sales_commission_rate
        }
        
        # Analyze deals
        with st.spinner("📊 Analyzing deal scenarios..."):
            deal_analyzer = DealAnalyzer()
            deal_analyses = deal_analyzer.analyze_deals(arv_result, property_data, scenarios)
        
        # Display results
        display_deal_results(deal_analyses, arv_result, property_data)

def display_deal_results(deal_analyses: List[DealAnalysis], arv_result: Dict, property_data: Dict):
    """Display comprehensive deal analysis results"""
    
    st.markdown('<div class="section-header">🎯 Deal Analysis Results</div>', unsafe_allow_html=True)
    
    # Sort deals by profitability
    sorted_deals = sorted(deal_analyses, key=lambda x: x.net_profit, reverse=True)
    
    # Best deal summary
    best_deal = sorted_deals[0]
    
    if best_deal.net_profit > 0:
        st.markdown(f"""
        <div class="deal-card">
            <h3>🏆 BEST DEAL: {best_deal.scenario_name.upper()}</h3>
            <div style="display: flex; justify-content: space-between; margin: 1rem 0;">
                <div><strong>Net Profit:</strong> ${best_deal.net_profit:,.0f}</div>
                <div><strong>ROI:</strong> {best_deal.roi:.1f}%</div>
                <div><strong>Deal Grade:</strong> {best_deal.deal_grade}</div>
            </div>
            <div><strong>Recommendation:</strong> {best_deal.recommendation}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="warning-card">
            <h3>⚠️ NO PROFITABLE SCENARIOS FOUND</h3>
            <div>Best scenario ({best_deal.scenario_name}) shows a loss of ${abs(best_deal.net_profit):,.0f}</div>
            <div><strong>Recommendation:</strong> Consider different renovation approach or pass on this deal</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Detailed scenario comparison
    st.markdown("### 📊 Scenario Comparison")
    
    comparison_data = []
    for deal in sorted_deals:
        comparison_data.append({
            "Scenario": deal.scenario_name,
            "Net Profit": f"${deal.net_profit:,.0f}",
            "ROI": f"{deal.roi:.1f}%",
            "Timeline": f"{deal.timeline_months} months" if hasattr(deal, 'timeline_months') else "N/A",
            "Deal Grade": deal.deal_grade,
            "Risk Level": deal.risk_level,
            "Recommendation": deal.recommendation
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True)
    
    # Visual comparison charts
    if len(deal_analyses) > 1:
        col1, col2 = st.columns(2)
        
        with col1:
            chart_data = pd.DataFrame([
                {"Scenario": deal.scenario_name, "Net Profit": deal.net_profit}
                for deal in deal_analyses
            ])
            st.bar_chart(chart_data.set_index("Scenario")["Net Profit"])
            st.caption("Net Profit Comparison")
        
        with col2:
            chart_data = pd.DataFrame([
                {"Scenario": deal.scenario_name, "ROI %": deal.roi}
                for deal in deal_analyses
            ])
            st.bar_chart(chart_data.set_index("Scenario")["ROI %"])
            st.caption("ROI Comparison")
    
    # Detailed breakdown for each scenario
    st.markdown("### 📋 Detailed Cost Breakdown")
    
    for i, deal in enumerate(sorted_deals):
        with st.expander(f"📊 {deal.scenario_name} - Detailed Analysis", expanded=(i==0)):
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**💰 Profitability Metrics**")
                st.metric("Net Profit", f"${deal.net_profit:,.0f}")
                st.metric("ROI", f"{deal.roi:.1f}%")
                st.metric("Profit Margin", f"{deal.profit_margin:.1f}%")
                st.metric("Annualized Return", f"{deal.annualized_return:.1f}%")
            
            with col2:
                st.markdown("**💸 Cost Breakdown**")
                st.metric("Purchase Price", f"${deal.purchase_price:,.0f}")
                st.metric("Renovation Cost", f"${deal.renovation_cost:,.0f}")
                st.metric("Holding Costs", f"${deal.holding_costs:,.0f}")
                st.metric("Selling Costs", f"${deal.selling_costs:,.0f}")
                st.metric("**Total Costs**", f"${deal.total_costs:,.0f}")
            
            with col3:
                st.markdown("**📈 Investment Analysis**")
                st.metric("ARV Estimate", f"${deal.arv_estimate:,.0f}")
                st.metric("Deal Grade", deal.deal_grade)
                st.metric("Risk Level", deal.risk_level)
                st.markdown(f"**Recommendation:** {deal.recommendation}")
    
    # Action buttons
    st.markdown("### 🎯 Next Steps")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🔄 Modify Scenarios"):
            st.session_state.current_step = 3
            st.rerun()
    
    with col2:
        if st.button("💰 Recalculate ARV"):
            st.session_state.current_step = 2
            st.rerun()
    
    with col3:
        if st.button("🏠 New Property"):
            # Reset all session state
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.session_state.current_step = 1
            st.rerun()
    
    # Export results
    st.markdown("### 💾 Export Results")
    
    results_data = {
        "property_info": {
            "address": st.session_state.verified_address,
            "square_feet": st.session_state.property_data["property_info"].square_feet,
            "bedrooms": st.session_state.property_data["property_info"].bedrooms,
            "bathrooms": st.session_state.property_data["property_info"].bathrooms,
            "year_built": st.session_state.property_data["property_info"].year_built
        },
        "arv_analysis": arv_result,
        "deal_analyses": [
            {
                "scenario_name": deal.scenario_name,
                "net_profit": deal.net_profit,
                "roi": deal.roi,
                "deal_grade": deal.deal_grade,
                "recommendation": deal.recommendation,
                "total_costs": deal.total_costs,
                "arv_estimate": deal.arv_estimate
            }
            for deal in deal_analyses
        ],
        "analysis_date": datetime.now().isoformat()
    }
    
    results_json = json.dumps(results_data, indent=2, default=str)
    
    st.download_button(
        label="📄 Download Analysis Results (JSON)",
        data=results_json,
        file_name=f"Real_Estate_Analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
        mime="application/json"
    )

def main():
    """Main application with step-by-step pipeline"""
    
    st.markdown('<div class="main-header">🏠 Integrated Real Estate Analyzer</div>', unsafe_allow_html=True)
    
    st.markdown("""
    **Complete Real Estate Investment Pipeline: Address Verification → ARV Calculation → Deal Analysis**
    
    This integrated system combines:
    • **Step 1:** MANDATORY Google Maps address verification
    • **Step 2:** AI-powered ARV calculation with market research
    • **Step 3:** Comprehensive deal analysis with multiple renovation scenarios
    
    Each step must be completed before proceeding to the next.
    """)
    
    # Check API status
    can_operate = check_api_status()
    
    if not can_operate:
        st.error("🚨 Required API keys are missing. Please add them to your environment variables:")
        if not os.getenv("OPENAI_API_KEY"):
            st.error("• OPENAI_API_KEY is required")
        if not os.getenv("GOOGLE_MAPS_API_KEY"):
            st.error("• GOOGLE_MAPS_API_KEY is required for address verification")
        if not (os.getenv("SERPER_API_KEY") or os.getenv("TAVILY_API_KEY")):
            st.error("• Either SERPER_API_KEY or TAVILY_API_KEY is required for web search")
        st.stop()
    
    # Pipeline execution based on current step
    if st.session_state.current_step == 1:
        step1_property_input()
    elif st.session_state.current_step == 2:
        step2_arv_calculation()
    elif st.session_state.current_step == 3:
        step3_deal_analysis()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
    <p>🤖 Powered by OpenAI GPT-4 • 📊 Live Economic Data • 🔍 Real-time Research • ✅ Address Verification • 💰 Deal Analysis</p>
    <p>Complete real estate investment analysis pipeline</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()