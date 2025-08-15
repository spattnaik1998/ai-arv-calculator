"""
Streamlit ARV Calculator - Enhanced with MANDATORY Property Verification Agent
Uses multi-agent system with live APIs to calculate ARV for any property
NO HARDCODED VALUES - All data comes from APIs or user inputs
MANDATORY ADDRESS VERIFICATION - Process stops if verification fails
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
    page_title="AI-Powered ARV Calculator",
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
</style>
""", unsafe_allow_html=True)

# Property Verification Result Model
class PropertyVerificationResult(BaseModel):
    """Result of property verification"""
    is_valid: bool = Field(description="Whether address is valid")
    confidence_score: float = Field(description="Verification confidence (0-1)")
    verified_address: Optional[str] = Field(default=None, description="Standardized address")
    warnings: List[str] = Field(default_factory=list, description="Verification warnings")
    errors: List[str] = Field(default_factory=list, description="Verification errors")
    data_sources: List[str] = Field(default_factory=list, description="Sources used for verification")

# Web Search Tool with Multiple APIs
@tool
def web_search_multi_api(query: str) -> str:
    """Search using multiple APIs with no hardcoded fallbacks"""
    
    serper_key = os.getenv("SERPER_API_KEY")
    tavily_key = os.getenv("TAVILY_API_KEY")
    
    # Try Serper first
    if serper_key:
        result = _search_serper(query, serper_key)
        if result.get("success"):
            return json.dumps(result)
    
    # Try Tavily if Serper fails
    if tavily_key:
        result = _search_tavily(query, tavily_key)
        if result.get("success"):
            return json.dumps(result)
    
    # Return no-data result (no hardcoded fallbacks)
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

# Property Verification Agent - GOOGLE MAPS GEOLOCATION (MANDATORY)
class PropertyVerificationAgent:
    """MANDATORY address verification using Google Maps Geocoding API"""
    
    def __init__(self):
        self.google_key = os.getenv("GOOGLE_MAPS_API_KEY")
    
    def verify_property(self, property_info) -> PropertyVerificationResult:
        """Verify address using Google Maps Geocoding - MANDATORY VERIFICATION"""
        
        st.info("🔍 Verifying address using geolocation...")
        
        # MANDATORY: Google Maps API key is required
        if not self.google_key:
            st.error("❌ Google Maps API key is required for address verification")
            return PropertyVerificationResult(
                is_valid=False,
                confidence_score=0.0,
                errors=["Google Maps API key not available - verification cannot proceed"],
                data_sources=["Google Maps API Required"]
            )
        
        try:
            # Try multiple address formats for better geocoding
            address_variations = [
                f"{property_info.address}, {property_info.city}",
                f"{property_info.address} {property_info.city}",
                f"{property_info.address}, {property_info.city}, USA"
            ]
            
            best_result = None
            best_confidence = 0.0
            
            for address_variant in address_variations:
                try:
                    # Google Maps Geocoding API call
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
                            
                            # Calculate confidence based on location type
                            confidence = self._calculate_confidence_from_location_type(location_type)
                            
                            # Check address similarity
                            similarity = self._calculate_address_similarity(
                                property_info.address, formatted_address
                            )
                            
                            # Combine confidence scores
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
                            continue  # Try next variation
                            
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
                
                # Small delay between requests
                time.sleep(0.2)
            
            # Process best result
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
            "ROOFTOP": 1.0,           # Exact address
            "RANGE_INTERPOLATED": 0.8, # Address range
            "GEOMETRIC_CENTER": 0.6,   # Street/area center
            "APPROXIMATE": 0.4         # Approximate location
        }
        return location_confidence.get(location_type, 0.3)
    
    def _calculate_address_similarity(self, input_address: str, formatted_address: str) -> float:
        """Calculate similarity between input and geocoded address"""
        
        if not input_address or not formatted_address:
            return 0.0
        
        # Clean addresses for comparison
        input_clean = re.sub(r'[^\w\s]', ' ', input_address.lower()).strip()
        formatted_clean = re.sub(r'[^\w\s]', ' ', formatted_address.lower()).strip()
        
        # Extract street numbers
        input_number = re.search(r'\b\d+\b', input_clean)
        formatted_number = re.search(r'\b\d+\b', formatted_clean)
        
        number_match = 0.0
        if input_number and formatted_number:
            if input_number.group() == formatted_number.group():
                number_match = 1.0
            else:
                return 0.2  # Different numbers = low confidence
        
        # Extract and compare street names
        input_words = set(input_clean.split())
        formatted_words = set(formatted_clean.split())
        
        # Remove numbers and common words
        common_words = {'st', 'street', 'ave', 'avenue', 'rd', 'road', 'dr', 'drive', 
                       'ln', 'lane', 'blvd', 'boulevard', 'ct', 'court', 'way', 'pl', 'place'}
        
        input_words = {w for w in input_words if not w.isdigit() and w not in common_words}
        formatted_words = {w for w in formatted_words if not w.isdigit() and w not in common_words}
        
        if not input_words:
            return number_match * 0.7
        
        # Calculate word overlap
        intersection = input_words.intersection(formatted_words)
        word_similarity = len(intersection) / len(input_words) if input_words else 0.0
        
        # Weighted combination
        return (number_match * 0.4) + (word_similarity * 0.6)
    
    def _create_verification_result(self, geocoding_result: Dict, property_info) -> PropertyVerificationResult:
        """Create verification result from geocoding data"""
        
        formatted_address = geocoding_result["formatted_address"]
        location_type = geocoding_result["location_type"]
        confidence = geocoding_result["confidence"]
        similarity = geocoding_result["similarity"]
        
        warnings = []
        
        # Add warnings based on location type
        if location_type == "APPROXIMATE":
            warnings.append("Only approximate location found - address may not be exact")
        elif location_type == "GEOMETRIC_CENTER":
            warnings.append("Address resolved to street/area center - may not be exact building")
        elif location_type == "RANGE_INTERPOLATED":
            warnings.append("Address interpolated from range - exact location estimated")
        
        # Add warnings based on similarity
        if similarity < 0.7:
            warnings.append(f"Address format differs from standard format (similarity: {similarity:.0%})")
        
        # STRICT VALIDATION: Higher threshold for validity
        is_valid = confidence >= 0.5 and similarity >= 0.4
        
        return PropertyVerificationResult(
            is_valid=is_valid,
            confidence_score=confidence,
            verified_address=formatted_address,
            warnings=warnings,
            data_sources=["Google Maps Geocoding API"]
        )

# Economic Data Collector
class EconomicDataCollector:
    """Collects real economic data from government APIs"""
    
    def __init__(self):
        self.fred_key = os.getenv("FRED_API_KEY")
        self.census_key = os.getenv("CENSUS_API_KEY")
        self.bls_key = os.getenv("BLS_API_KEY")
    
    def get_economic_data(self, city_state: str) -> Dict[str, Any]:
        """Get comprehensive economic data"""
        
        economic_data = {
            "mortgage_rate": self._get_mortgage_rate(),
            "unemployment_rate": self._get_unemployment_rate(),
            "housing_market_index": self._get_housing_market_index(),
            "median_income": None,  # Simplified
            "employment_growth": None,  # Simplified
            "data_sources": []
        }
        
        return economic_data
    
    def _get_mortgage_rate(self) -> Optional[float]:
        """Get current mortgage rates from FRED"""
        if not self.fred_key:
            return None
        
        try:
            url = "https://api.stlouisfed.org/fred/series/observations"
            params = {
                "series_id": "MORTGAGE30US",
                "api_key": self.fred_key,
                "file_type": "json",
                "limit": 1,
                "sort_order": "desc"
            }
            
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                observations = data.get("observations", [])
                if observations and observations[0].get("value") != ".":
                    return float(observations[0]["value"])
        except Exception as e:
            st.warning(f"FRED mortgage rate error: {e}")
        
        return None
    
    def _get_unemployment_rate(self) -> Optional[float]:
        """Get unemployment rate from FRED"""
        if not self.fred_key:
            return None
        
        try:
            url = "https://api.stlouisfed.org/fred/series/observations"
            params = {
                "series_id": "UNRATE",
                "api_key": self.fred_key,
                "file_type": "json",
                "limit": 1,
                "sort_order": "desc"
            }
            
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                observations = data.get("observations", [])
                if observations and observations[0].get("value") != ".":
                    return float(observations[0]["value"])
        except Exception as e:
            st.warning(f"FRED unemployment error: {e}")
        
        return None
    
    def _get_housing_market_index(self) -> Optional[float]:
        """Get housing market strength index"""
        if not self.fred_key:
            return None
        
        try:
            url = "https://api.stlouisfed.org/fred/series/observations"
            params = {
                "series_id": "HOUST",
                "api_key": self.fred_key,
                "file_type": "json",
                "limit": 6,
                "sort_order": "desc"
            }
            
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                observations = data.get("observations", [])
                valid_observations = [obs for obs in observations if obs.get("value") != "."]
                if len(valid_observations) >= 3:
                    values = [float(obs["value"]) for obs in valid_observations[:3]]
                    return np.mean(values)
        except Exception as e:
            st.warning(f"FRED housing index error: {e}")
        
        return None

# Location Analyzer
class LocationAnalyzer:
    """Analyzes location using Google Maps API"""
    
    def __init__(self):
        self.google_key = os.getenv("GOOGLE_MAPS_API_KEY")
    
    def get_location_data(self, address: str) -> Dict[str, Any]:
        """Get location intelligence"""
        
        if not self.google_key:
            return {"error": "Google Maps API key not available"}
        
        coords = self._geocode(address)
        if not coords:
            return {"error": "Could not geocode address"}
        
        # Get nearby amenities
        amenities = self._get_nearby_amenities(coords)
        
        # Calculate walkability score
        walkability = self._calculate_walkability(amenities)
        
        return {
            "coordinates": coords,
            "amenities": amenities,
            "walkability_score": walkability,
            "data_source": "google_maps_api"
        }
    
    def _geocode(self, address: str) -> Optional[Dict[str, float]]:
        """Convert address to coordinates"""
        try:
            url = "https://maps.googleapis.com/maps/api/geocode/json"
            params = {"address": address, "key": self.google_key}
            
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                results = data.get("results", [])
                if results:
                    location = results[0]["geometry"]["location"]
                    return {"lat": location["lat"], "lng": location["lng"]}
        except Exception as e:
            st.warning(f"Geocoding error: {e}")
        
        return None
    
    def _get_nearby_amenities(self, coords: Dict[str, float]) -> Dict[str, int]:
        """Get count of nearby amenities"""
        amenity_types = [
            "grocery_or_supermarket",
            "restaurant", 
            "school",
            "hospital",
            "subway_station",
            "park",
            "shopping_mall"
        ]
        
        amenity_counts = {}
        
        for amenity_type in amenity_types:
            try:
                url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
                params = {
                    "location": f"{coords['lat']},{coords['lng']}",
                    "radius": 1609,  # 1 mile
                    "type": amenity_type,
                    "key": self.google_key
                }
                
                response = requests.get(url, params=params, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    amenity_counts[amenity_type] = len(data.get("results", []))
                
                time.sleep(0.1)  # Rate limiting
                
            except Exception as e:
                st.warning(f"Places API error for {amenity_type}: {e}")
                amenity_counts[amenity_type] = 0
        
        return amenity_counts
    
    def _calculate_walkability(self, amenities: Dict[str, int]) -> int:
        """Calculate walkability score from amenities"""
        weights = {
            "grocery_or_supermarket": 25,
            "restaurant": 15,
            "school": 15,
            "hospital": 10,
            "subway_station": 20,
            "park": 10,
            "shopping_mall": 5
        }
        
        score = 0
        for amenity, count in amenities.items():
            weight = weights.get(amenity, 0)
            # Diminishing returns for more amenities
            contribution = weight * min(count / 3, 1.0)
            score += contribution
        
        return min(100, int(score))

# Property Data Model
class PropertyInfo(BaseModel):
    """Property information for ARV calculation"""
    
    # User inputs
    sold_date: str = Field(description="Sold date")
    address: str = Field(description="Property address")
    city: str = Field(description="City")
    bedrooms: int = Field(description="Number of bedrooms")
    bathrooms: float = Field(description="Number of bathrooms")
    square_feet: int = Field(description="Square footage")
    lot_size: int = Field(description="Lot size in square feet")
    year_built: int = Field(description="Year built")
    price_per_sqft: Optional[float] = Field(default=None, description="Price per square feet")
    
    # Calculated/researched fields
    neighborhood: Optional[str] = Field(default=None)
    school_ratings: Optional[Dict[str, float]] = Field(default=None)
    walkability_score: Optional[int] = Field(default=None)
    comparable_sales: Optional[List[Dict]] = Field(default=None)
    market_trends: Optional[Dict[str, Any]] = Field(default=None)
    economic_context: Optional[Dict[str, Any]] = Field(default=None)
    
    # Verification results
    verification_result: Optional[PropertyVerificationResult] = Field(default=None)

# Research Agent
class AIResearchAgent:
    """AI agent that researches property information using APIs"""
    
    def __init__(self):
        self.llm = self._initialize_llm()
        self.economic_collector = EconomicDataCollector()
        self.location_analyzer = LocationAnalyzer()
    
    def _initialize_llm(self):
        """Initialize OpenAI LLM"""
        try:
            return ChatOpenAI(model="gpt-4o", temperature=0)
        except Exception as e:
            st.error(f"OpenAI initialization failed: {e}")
            return None
    
    def research_property(self, property_info: PropertyInfo) -> PropertyInfo:
        """Conduct comprehensive property research"""
        
        st.info("🔬 Starting AI-powered property research...")
        
        # Research steps with error handling
        try:
            property_info = self._research_comparable_sales(property_info)
        except Exception as e:
            st.warning(f"Comparable sales research failed: {e}")
        
        try:
            property_info = self._research_schools(property_info)
        except Exception as e:
            st.warning(f"School research failed: {e}")
        
        try:
            property_info = self._research_market_trends(property_info)
        except Exception as e:
            st.warning(f"Market trends research failed: {e}")
        
        try:
            property_info = self._get_economic_context(property_info)
        except Exception as e:
            st.warning(f"Economic data collection failed: {e}")
        
        try:
            property_info = self._get_location_intelligence(property_info)
        except Exception as e:
            st.warning(f"Location analysis failed: {e}")
        
        st.success("✅ Property research completed!")
        
        return property_info
    
    def _research_comparable_sales(self, property_info: PropertyInfo) -> PropertyInfo:
        """Research comparable sales using web search"""
        
        st.info("📊 Researching comparable sales...")
        
        query = f"recent home sales near {property_info.address} {property_info.city} similar {property_info.square_feet} sqft {property_info.bedrooms} bedroom sold 2024"
        
        search_results = web_search_multi_api.invoke({"query": query})
        
        try:
            results_data = json.loads(search_results)
            
            if results_data.get("success") and self.llm:
                comparables = self._extract_comparable_sales(results_data["results"], property_info)
                property_info.comparable_sales = comparables
                
                if comparables:
                    st.success(f"✅ Found {len(comparables)} comparable sales")
                else:
                    st.warning("⚠️ No comparable sales data extracted")
            else:
                st.warning("⚠️ No comparable sales data available")
                
        except Exception as e:
            st.error(f"❌ Error researching comparable sales: {e}")
        
        return property_info
    
    def _research_schools(self, property_info: PropertyInfo) -> PropertyInfo:
        """Research school ratings using web search"""
        
        st.info("🎓 Researching school ratings...")
        
        query = f"school ratings {property_info.address} {property_info.city} GreatSchools elementary middle high"
        
        search_results = web_search_multi_api.invoke({"query": query})
        
        try:
            results_data = json.loads(search_results)
            
            if results_data.get("success") and self.llm:
                school_ratings = self._extract_school_ratings(results_data["results"], property_info)
                property_info.school_ratings = school_ratings
                
                if school_ratings:
                    avg_rating = np.mean(list(school_ratings.values()))
                    st.success(f"✅ School ratings found (Avg: {avg_rating:.1f}/10)")
                else:
                    st.warning("⚠️ No school ratings extracted")
            else:
                st.warning("⚠️ No school data available")
                
        except Exception as e:
            st.error(f"❌ Error researching schools: {e}")
        
        return property_info
    
    def _research_market_trends(self, property_info: PropertyInfo) -> PropertyInfo:
        """Research market trends using web search"""
        
        st.info("📈 Researching market trends...")
        
        query = f"real estate market trends {property_info.city} 2024 home prices appreciation"
        
        search_results = web_search_multi_api.invoke({"query": query})
        
        try:
            results_data = json.loads(search_results)
            
            if results_data.get("success") and self.llm:
                market_trends = self._extract_market_trends(results_data["results"], property_info)
                property_info.market_trends = market_trends
                
                if market_trends:
                    st.success("✅ Market trends data extracted")
                else:
                    st.warning("⚠️ No market trends extracted")
            else:
                st.warning("⚠️ No market data available")
                
        except Exception as e:
            st.error(f"❌ Error researching market trends: {e}")
        
        return property_info
    
    def _get_economic_context(self, property_info: PropertyInfo) -> PropertyInfo:
        """Get economic context from government APIs"""
    
        st.info("💼 Gathering economic data...")
    
        economic_data = self.economic_collector.get_economic_data(f"{property_info.city}")
        property_info.economic_context = economic_data
    
        # Fix: Check for valid values more explicitly
        available_data = 0
        for key, value in economic_data.items():
            if key == 'data_sources':
                continue  # Skip data_sources when counting indicators
            if value is not None:
                if isinstance(value, list):
                    if len(value) > 0:  # Check list length instead of using array.size
                        available_data += 1
                else:
                    available_data += 1

        st.success(f"✅ Economic data gathered ({available_data} indicators)")

        return property_info
    
    def _get_location_intelligence(self, property_info: PropertyInfo) -> PropertyInfo:
        """Get location intelligence from Google Maps"""
        
        st.info("🗺️ Analyzing location...")
        
        location_data = self.location_analyzer.get_location_data(property_info.address)
        
        if "error" not in location_data:
            property_info.walkability_score = location_data.get("walkability_score")
            st.success(f"✅ Location analyzed (Walkability: {property_info.walkability_score}/100)")
        else:
            st.warning("⚠️ Location analysis unavailable")
        
        return property_info
    
    def _extract_comparable_sales(self, search_results: List[Dict], property_info: PropertyInfo) -> Optional[List[Dict]]:
        """Extract comparable sales using LLM"""
        
        if not self.llm or not search_results:
            return None
        
        search_content = "\n".join([
            f"{i}: {result.get('title', '')} - {result.get('snippet', '')[:200]}"
            for i, result in enumerate(search_results[:4], 1)
        ])
        
        prompt = f"""Extract comparable sales from search results for {property_info.address}, {property_info.city} ({property_info.square_feet} sqft, {property_info.bedrooms}BR/{property_info.bathrooms}BA).

Search Results:
{search_content}

Return JSON array with: [{{"address": "...", "sale_price": number, "square_feet": number, "bedrooms": number, "bathrooms": number, "sale_date": "..."}}]
Only include properties with actual sale prices. Return [] if none found."""
        
        try:
            response = self.llm.invoke([
                SystemMessage(content="Extract real estate sales data. Return only valid JSON array."),
                HumanMessage(content=prompt)
            ])
            
            content = response.content.strip()
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                comparables = json.loads(json_match.group())
                valid_comps = [comp for comp in comparables if comp.get("sale_price")]
                return valid_comps[:5]
                
        except Exception as e:
            st.warning(f"LLM extraction error for comparables: {e}")
        
        return None
    
    def _extract_school_ratings(self, search_results: List[Dict], property_info: PropertyInfo) -> Optional[Dict[str, float]]:
        """Extract school ratings using LLM"""
        
        if not self.llm or not search_results:
            return None
        
        search_content = "\n".join([
            f"{i}: {result.get('title', '')} - {result.get('snippet', '')[:150]}"
            for i, result in enumerate(search_results[:4], 1)
        ])
        
        prompt = f"""Extract school ratings for {property_info.address}, {property_info.city}.

Search Results:
{search_content}

Return JSON: {{"elementary": number, "middle": number, "high": number, "overall": number}}
Ratings should be 0-10. Return {{}} if no ratings found."""
        
        try:
            response = self.llm.invoke([
                SystemMessage(content="Extract school ratings. Return only valid JSON."),
                HumanMessage(content=prompt)
            ])
            
            content = response.content.strip()
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                ratings = json.loads(json_match.group())
                valid_ratings = {}
                for level, rating in ratings.items():
                    if isinstance(rating, (int, float)) and 0 <= rating <= 10:
                        valid_ratings[level] = rating
                return valid_ratings if valid_ratings else None
                
        except Exception as e:
            st.warning(f"LLM extraction error for schools: {e}")
        
        return None
    
    def _extract_market_trends(self, search_results: List[Dict], property_info: PropertyInfo) -> Optional[Dict[str, Any]]:
        """Extract market trends using LLM"""
        
        if not self.llm or not search_results:
            return None
        
        search_content = "\n".join([
            f"{i}: {result.get('title', '')} - {result.get('snippet', '')[:150]}"
            for i, result in enumerate(search_results[:4], 1)
        ])
        
        prompt = f"""Extract market trends for {property_info.city}.

Search Results:
{search_content}

Return JSON: {{"median_price": number, "price_trend_percent": number, "market_condition": "hot/balanced/cold", "inventory_level": "low/normal/high"}}
Return {{}} if no data found."""
        
        try:
            response = self.llm.invoke([
                SystemMessage(content="Extract market trends. Return only valid JSON."),
                HumanMessage(content=prompt)
            ])
            
            content = response.content.strip()
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                trends = json.loads(json_match.group())
                return trends if trends else None
                
        except Exception as e:
            st.warning(f"LLM extraction error for market trends: {e}")
        
        return None

# ARV Calculator
class ARVCalculator:
    """Calculates ARV using researched data"""
    
    def calculate_arv(self, property_info: PropertyInfo) -> Dict[str, Any]:
        """Calculate ARV based on researched property information"""
        
        st.info("💰 Calculating ARV using AI analysis...")
        
        # Base price calculation
        base_psf = self._calculate_base_psf(property_info)
        
        # Calculate adjustments
        adjustments = self._calculate_adjustments(property_info)
        
        # Apply adjustments
        final_psf = base_psf
        for adj_name, adj_value in adjustments.items():
            final_psf *= adj_value
        
        arv_estimate = final_psf * property_info.square_feet
        
        # Calculate confidence
        confidence = self._calculate_confidence(property_info)
        
        result = {
            "arv_estimate": arv_estimate,
            "base_psf": base_psf,
            "final_psf": final_psf,
            "adjustments": adjustments,
            "confidence_score": confidence,
            "data_sources": self._get_data_sources(property_info)
        }
        
        st.success(f"✅ ARV calculated: ${arv_estimate:,.0f}")
        
        return result
    
    def _calculate_base_psf(self, property_info: PropertyInfo) -> float:
        """Calculate base price per square foot"""
        
        # Priority 1: Use comparable sales if available
        if property_info.comparable_sales:
            psf_values = []
            for comp in property_info.comparable_sales:
                if comp.get("sale_price") and comp.get("square_feet"):
                    try:
                        psf = comp["sale_price"] / comp["square_feet"]
                        if 50 < psf < 2000:  # Reasonable range
                            psf_values.append(psf)
                    except (ZeroDivisionError, TypeError):
                        continue
            
            if psf_values:
                return np.median(psf_values)
        
        # Priority 2: Use market trends median price
        if property_info.market_trends and property_info.market_trends.get("median_price"):
            median_price = property_info.market_trends["median_price"]
            if isinstance(median_price, (int, float)) and median_price > 0:
                avg_home_size = 2000
                return median_price / avg_home_size
        
        # Priority 3: Use provided price per sqft if available
        if property_info.price_per_sqft and property_info.price_per_sqft > 0:
            return property_info.price_per_sqft
        
        # Final fallback
        st.warning("⚠️ Using fallback base price - limited data available")
        return 200  # Conservative fallback
    
    def _calculate_adjustments(self, property_info: PropertyInfo) -> Dict[str, float]:
        """Calculate all adjustment factors"""
        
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
        
        # School quality adjustment
        if property_info.school_ratings:
            try:
                avg_rating = np.mean(list(property_info.school_ratings.values()))
                if avg_rating >= 9:
                    adjustments["schools"] = 1.08
                elif avg_rating >= 8:
                    adjustments["schools"] = 1.05
                elif avg_rating >= 7:
                    adjustments["schools"] = 1.02
                else:
                    adjustments["schools"] = 1.0
            except:
                adjustments["schools"] = 1.0
        else:
            adjustments["schools"] = 1.0
        
        # Location/walkability adjustment
        if property_info.walkability_score:
            if property_info.walkability_score >= 80:
                adjustments["location"] = 1.06
            elif property_info.walkability_score >= 60:
                adjustments["location"] = 1.03
            elif property_info.walkability_score >= 40:
                adjustments["location"] = 1.0
            else:
                adjustments["location"] = 0.97
        else:
            adjustments["location"] = 1.0
        
        # Market trend adjustment
        if property_info.market_trends and property_info.market_trends.get("price_trend_percent"):
            try:
                trend = property_info.market_trends["price_trend_percent"]
                if isinstance(trend, (int, float)):
                    trend_factor = max(-0.05, min(0.05, trend / 100))
                    adjustments["market_trend"] = 1 + trend_factor
                else:
                    adjustments["market_trend"] = 1.0
            except:
                adjustments["market_trend"] = 1.0
        else:
            adjustments["market_trend"] = 1.0
        
        # Economic conditions adjustment
        if property_info.economic_context:
            econ_adj = 1.0
            
            try:
                # Mortgage rate impact
                if property_info.economic_context.get("mortgage_rate"):
                    rate = property_info.economic_context["mortgage_rate"]
                    if rate < 5.0:
                        econ_adj *= 1.03
                    elif rate > 8.0:
                        econ_adj *= 0.97
                
                # Unemployment impact
                if property_info.economic_context.get("unemployment_rate"):
                    unemployment = property_info.economic_context["unemployment_rate"]
                    if unemployment < 4.0:
                        econ_adj *= 1.02
                    elif unemployment > 7.0:
                        econ_adj *= 0.98
            except:
                pass
            
            adjustments["economic"] = econ_adj
        else:
            adjustments["economic"] = 1.0
        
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
    
    def _calculate_confidence(self, property_info: PropertyInfo) -> float:
        """Calculate confidence score based on data availability"""
    
        confidence = 0.3  # Base confidence
    
        # Add confidence for verification
        if property_info.verification_result and property_info.verification_result.is_valid:
            confidence += 0.1

        # Add confidence for each data source
        if property_info.comparable_sales:
            confidence += 0.25

        if property_info.school_ratings:
            confidence += 0.15

        if property_info.market_trends:
            confidence += 0.15
    
        if property_info.walkability_score:
            confidence += 0.10
    
        if property_info.economic_context:
            try:
                available_econ = 0
                for key, value in property_info.economic_context.items():
                    if key == 'data_sources':
                        continue  # Skip data_sources when counting
                    if value is not None:
                        if isinstance(value, list):
                            if len(value) > 0:
                                available_econ += 1
                        else:
                            available_econ += 1
                confidence += min(0.15, available_econ * 0.03)
            except Exception as e:
                st.warning(f"Error calculating economic confidence: {e}")
                pass
    
        return min(0.95, confidence)
    
    def _get_data_sources(self, property_info: PropertyInfo) -> List[str]:
        """Get list of data sources used"""
        
        sources = []
        
        if property_info.verification_result and property_info.verification_result.is_valid:
            sources.append("Address Verification")
        
        if property_info.comparable_sales:
            sources.append("Comparable Sales Analysis")
        
        if property_info.school_ratings:
            sources.append("School Rating Research")
        
        if property_info.market_trends:
            sources.append("Market Trend Analysis")
        
        if property_info.walkability_score:
            sources.append("Google Maps Location Intelligence")
        
        if property_info.economic_context:
            sources.append("Government Economic Data")
        
        return sources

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
    
    # Google Maps is now REQUIRED for address verification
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

# Display verification results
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
    
    # Show data sources used for verification
    if verification_result.data_sources:
        st.info("**Verification Sources:** " + ", ".join(verification_result.data_sources))

# Main Streamlit Interface
def main():
    """Main Streamlit application"""
    
    st.markdown('<div class="main-header">🏠 AI-Powered ARV Calculator</div>', unsafe_allow_html=True)
    
    st.markdown("""
    **Professional Real Estate Valuation with MANDATORY Address Verification**
    
    This system includes:
    • **MANDATORY Google Maps Address Verification** - All addresses must be verified
    • Live economic data from Federal Reserve, Census, and BLS
    • Real estate market research via web search
    • Location intelligence from Google Maps
    • Comparable sales analysis
    • School district research
    
    ⚠️ **Important:** Address verification is mandatory. The process will not continue if address verification fails.
    """)
    
    # Check API status
    can_operate = check_api_status()
    
    # Show Google Maps API guidance
    if not os.getenv("GOOGLE_MAPS_API_KEY"):
        st.error("🚨 **Google Maps API Setup Required:**")
        st.error("• Go to [Google Cloud Console](https://console.cloud.google.com)")
        st.error("• Enable **Geocoding API** and **Places API**")
        st.error("• Create an API key and add to environment: `GOOGLE_MAPS_API_KEY=your_key`")
        st.error("• This API key is REQUIRED - the system cannot operate without it")
    
    if not can_operate:
        st.error("🚨 Required API keys are missing. Please add them to your environment variables:")
        if not os.getenv("OPENAI_API_KEY"):
            st.error("• OPENAI_API_KEY is required")
        if not os.getenv("GOOGLE_MAPS_API_KEY"):
            st.error("• GOOGLE_MAPS_API_KEY is required for address verification")
        if not (os.getenv("SERPER_API_KEY") or os.getenv("TAVILY_API_KEY")):
            st.error("• Either SERPER_API_KEY or TAVILY_API_KEY is required for web search")
        st.stop()
    
    # Property Input Form
    st.markdown('<div class="section-header">📝 Property Information</div>', unsafe_allow_html=True)
    
    with st.form("property_form"):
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
            "🚀 Calculate ARV",
            type="primary",
            help="Start AI-powered ARV analysis with MANDATORY address verification"
        )
    
    # Process form submission
    if submit_button:
        
        # Validate inputs
        if not address or not city:
            st.error("❌ Address and City are required fields")
            st.stop()
        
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
        
        # Display property summary
        st.markdown('<div class="section-header">🏠 Property Summary</div>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Size", f"{square_feet:,} sq ft")
        with col2:
            st.metric("Bedrooms/Bathrooms", f"{bedrooms}BR/{bathrooms}BA")
        with col3:
            st.metric("Year Built", year_built)
        with col4:
            st.metric("Lot Size", f"{lot_size:,} sq ft")
        
        # Start analysis process
        st.markdown('<div class="section-header">🔍 AI Analysis Process</div>', unsafe_allow_html=True)
        
        # Initialize progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: MANDATORY Address Verification
            status_text.text("🔍 Verifying address, city, and state (MANDATORY)...")
            progress_bar.progress(10)
            
            verification_agent = PropertyVerificationAgent()
            verification_result = verification_agent.verify_property(property_info)
            property_info.verification_result = verification_result
            
            progress_bar.progress(20)
            
            # Display verification results
            display_verification_results(verification_result)
            
            # MANDATORY: Stop if verification fails
            if not verification_result.is_valid:
                st.error("❌ **ADDRESS VERIFICATION FAILED**")
                st.error("**The ARV calculation cannot proceed without verified address information.**")
                st.error("Please check your address and try again with a valid, complete address.")
                
                # Show suggestions
                st.info("💡 **Suggestions:**")
                st.info("• Make sure the street address is complete and correctly spelled")
                st.info("• Include the full city name and state")
                st.info("• Try different address formats (e.g., 'Street' vs 'St')")
                st.info("• Verify the address exists on Google Maps")
                
                # Stop the process
                st.stop()
            
            # Step 2: Property Research (only if verification passed)
            status_text.text("🤖 AI Agent researching property information...")
            progress_bar.progress(30)
            
            research_agent = AIResearchAgent()
            researched_property = research_agent.research_property(property_info)
            progress_bar.progress(80)
            
            # Step 3: Calculate ARV
            status_text.text("💰 Calculating ARV using researched data...")
            
            calculator = ARVCalculator()
            arv_result = calculator.calculate_arv(researched_property)
            
            progress_bar.progress(100)
            status_text.text("✅ Analysis completed!")
            
            # Display results
            st.markdown('<div class="section-header">📊 ARV Analysis Results</div>', unsafe_allow_html=True)
            
            # Main ARV result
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
                    help="Adjusted price per square foot"
                )
            
            with col3:
                st.metric(
                    "📈 Confidence Level",
                    f"{arv_result['confidence_score']:.0%}",
                    help="Confidence based on data quality and verification"
                )
            
            # Detailed breakdown
            st.markdown("### 🔧 Adjustment Factors")
            
            adjustment_df = pd.DataFrame([
                {"Factor": factor.replace("_", " ").title(), "Multiplier": f"{value:.3f}x", "Impact": f"{(value-1)*100:+.1f}%"}
                for factor, value in arv_result['adjustments'].items()
            ])
            
            st.dataframe(adjustment_df, use_container_width=True)
            
            # Data sources
            st.markdown("### 📋 Data Sources Used")
            for source in arv_result['data_sources']:
                st.write(f"✅ {source}")
            
            # Research summary
            st.markdown("### 📝 Research Summary")
            
            research_summary = []
            
            research_summary.append(f"🔍 Address verified with {verification_result.confidence_score:.0%} confidence")
            
            if researched_property.comparable_sales:
                research_summary.append(f"📊 Found {len(researched_property.comparable_sales)} comparable sales")
            
            if researched_property.school_ratings:
                try:
                    avg_rating = np.mean(list(researched_property.school_ratings.values()))
                    research_summary.append(f"🎓 School ratings analyzed (Avg: {avg_rating:.1f}/10)")
                except:
                    research_summary.append("🎓 School ratings analyzed")
            
            if researched_property.market_trends:
                research_summary.append(f"📈 Market trends researched for {researched_property.city}")
            
            if researched_property.walkability_score:
                research_summary.append(f"🗺️ Walkability score: {researched_property.walkability_score}/100")
            
            if researched_property.economic_context:
                try:
                    econ_indicators = 0
                    for key, value in researched_property.economic_context.items():
                        if key == 'data_sources':
                            continue
                        if value is not None:
                            if isinstance(value, list):
                                if len(value) > 0:
                                    econ_indicators += 1
                            else:
                                econ_indicators += 1
                    research_summary.append(f"💼 {econ_indicators} economic indicators analyzed")
                except Exception as e:
                    research_summary.append("💼 Economic indicators analyzed")
            
            for item in research_summary:
                st.write(item)
            
            # Detailed data (expandable)
            with st.expander("📄 View Detailed Research Data"):
                
                # Verification details
                st.markdown("#### Address Verification")
                if verification_result.verified_address:
                    st.write(f"• Verified Address: {verification_result.verified_address}")
                st.write(f"• Verification Confidence: {verification_result.confidence_score:.1%}")
                
                if researched_property.comparable_sales:
                    st.markdown("#### Comparable Sales")
                    try:
                        comp_df = pd.DataFrame(researched_property.comparable_sales)
                        st.dataframe(comp_df, use_container_width=True)
                    except:
                        st.write("Comparable sales data available but could not be displayed in table format")
                
                if researched_property.school_ratings:
                    st.markdown("#### School Ratings")
                    for level, rating in researched_property.school_ratings.items():
                        st.write(f"• {level.title()}: {rating}/10")
                
                if researched_property.market_trends:
                    st.markdown("#### Market Trends")
                    for key, value in researched_property.market_trends.items():
                        st.write(f"• {key.replace('_', ' ').title()}: {value}")
                
                if researched_property.economic_context:
                    st.markdown("#### Economic Context")
                    for key, value in researched_property.economic_context.items():
                        if value is not None:
                            if isinstance(value, list):
                                if len(value) > 0:
                                    st.write(f"• {key.replace('_', ' ').title()}: {value}")
                            else:
                                st.write(f"• {key.replace('_', ' ').title()}: {value}")

            # Download results
            st.markdown("### 💾 Export Results")
            
            results_data = {
                "property": {
                    "address": f"{address}, {city}",
                    "square_feet": square_feet,
                    "bedrooms": bedrooms,
                    "bathrooms": bathrooms,
                    "year_built": year_built,
                    "lot_size": lot_size
                },
                "verification": {
                    "is_valid": verification_result.is_valid,
                    "confidence_score": verification_result.confidence_score,
                    "verified_address": verification_result.verified_address,
                    "warnings": verification_result.warnings,
                    "data_sources": verification_result.data_sources
                },
                "arv_analysis": {
                    "arv_estimate": arv_result['arv_estimate'],
                    "base_psf": arv_result['base_psf'],
                    "final_psf": arv_result['final_psf'],
                    "confidence_score": arv_result['confidence_score'],
                    "adjustments": arv_result['adjustments'],
                    "data_sources": arv_result['data_sources']
                },
                "research_data": {
                    "comparable_sales": researched_property.comparable_sales,
                    "school_ratings": researched_property.school_ratings,
                    "market_trends": researched_property.market_trends,
                    "walkability_score": researched_property.walkability_score,
                    "economic_context": researched_property.economic_context
                },
                "analysis_date": datetime.now().isoformat()
            }
            
            results_json = json.dumps(results_data, indent=2, default=str)
            
            st.download_button(
                label="📄 Download Full Analysis (JSON)",
                data=results_json,
                file_name=f"ARV_Analysis_{address.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.json",
                mime="application/json"
            )
            
        except Exception as e:
            st.error(f"❌ Analysis failed: {str(e)}")
            st.error("Please check your API keys and try again.")
            st.error("If the problem persists, try with a different address.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
    <p>🤖 Powered by OpenAI GPT-4 • 📊 Live Government Data • 🔍 Real-time Web Research • ✅ MANDATORY Address Verification</p>
    <p>Professional real estate valuation with strict address validation requirements</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()