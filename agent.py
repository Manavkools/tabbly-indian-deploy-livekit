import asyncio
import logging
import json
import os
from datetime import datetime
import time
import wave
import numpy as np
from pathlib import Path
from typing import Union, Dict, Any, List, Optional
import re
import httpx
from urllib.parse import urlencode, quote
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
import mysql.connector

from livekit import agents, rtc, api
from livekit.agents import AgentSession, Agent, RoomInputOptions, AudioConfig, BackgroundAudioPlayer, BuiltinAudioClip, get_job_context, tts, tokenize, UserStateChangedEvent
from livekit.plugins import (
    openai,
    cartesia,
    elevenlabs,
    deepgram,
    noise_cancellation,
    silero,
    speechify,
    groq,
    inworld,
    sarvam,  # <-- Added sarvam import
    smallestai,  # <-- Added smallestai import
    assemblyai,  # <-- Added assemblyai import
    soniox,  # <-- Added soniox import
    google,  # Google Gemini LLM plugin
)
from livekit.api import DeleteRoomRequest
from livekit.agents import RunContext, function_tool

logger = logging.getLogger("background-audio")

load_dotenv(dotenv_path=".env.local")

# Global variables to store context for function tools
global_participant_identity = "unknown"
global_audio_recorder = None

# Add global transcript counter
global participant_transcript_count
participant_transcript_count = {}

# Global singletons/utilities
S3_CLIENT_SINGLETON = None
global_call_ending = False
global_api_call_in_progress = False  # Flag to prevent call ending during API calls

# Global HTTP client for API tools
HTTP_CLIENT = None

def get_http_client():
    """Get or create HTTP client singleton for API tool calls."""
    global HTTP_CLIENT
    if HTTP_CLIENT is None:
        HTTP_CLIENT = httpx.AsyncClient(timeout=30.0, follow_redirects=True)
    return HTTP_CLIENT

def get_s3_client():
    global S3_CLIENT_SINGLETON
    if S3_CLIENT_SINGLETON is None:
        S3_CLIENT_SINGLETON = boto3.client(
            "s3",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_DEFAULT_REGION", "ap-south-1"),
        )
    return S3_CLIENT_SINGLETON

# Add this function definition for proper room deletion
async def hangup_call():
    ctx = get_job_context()
    if ctx is None:
        # Not running in a job context
        logger.warning("Not running in a job context, cannot delete room")
        return
    
    try:
        logger.info(f"Hanging up call for room: {ctx.room.name}")
        await ctx.api.room.delete_room(
            api.DeleteRoomRequest(
                room=ctx.room.name,
            )
        )
        logger.info(f"Room {ctx.room.name} deleted successfully via hangup_call")
    except Exception as e:
        logger.error(f"Failed to delete room {ctx.room.name} via hangup_call: {e}")

# API Tool Execution Helper Functions
def normalize_transcribed_text(text: str) -> str:
    """Normalize transcribed text to API format.
    Converts 'O-S five zero seven one five four' -> 'OS507154'
    Converts 'O S five zero seven one five four' -> 'OS507154'
    """
    if not text or not isinstance(text, str):
        return text
    
    # Convert to uppercase for consistency
    text = text.upper().strip()
    
    # Map spelled-out numbers to digits
    number_map = {
        'ZERO': '0', 'ONE': '1', 'TWO': '2', 'THREE': '3', 'FOUR': '4',
        'FIVE': '5', 'SIX': '6', 'SEVEN': '7', 'EIGHT': '8', 'NINE': '9',
        'OH': '0'
    }
    
    # First, handle hyphenated patterns - remove all hyphens between alphanumeric characters
    # This handles: "O-S-5-0-7-1-5-4" -> "OS507154"
    text = re.sub(r'([A-Z0-9])-([A-Z0-9])', r'\1\2', text)
    
    # Split by spaces and process each word
    words = text.split()
    normalized_parts = []
    
    for word in words:
        # Remove remaining hyphens, dots, and other separators
        word = word.replace('-', '').replace('.', '').replace('_', '').strip()
        
        if not word:
            continue
        
        # Check if it's a spelled-out number
        if word in number_map:
            normalized_parts.append(number_map[word])
        # Check if it's already a digit
        elif word.isdigit():
            normalized_parts.append(word)
        # Check if it's a single letter that might be "O" (could be zero or letter O)
        elif len(word) == 1 and word.isalpha():
            # If it's "O" and we're in a context with numbers, treat as zero
            # Otherwise, keep as letter
            if word == 'O' and normalized_parts and any(c.isdigit() for c in ''.join(normalized_parts)):
                # If we already have digits, "O" is likely zero
                normalized_parts.append('0')
            else:
                normalized_parts.append(word)
        # Check if it's alphanumeric (like "OS", "A1", etc.)
        elif word.isalnum():
            normalized_parts.append(word)
        # If it contains digits, extract them
        elif any(c.isdigit() for c in word):
            # Extract alphanumeric characters
            alnum_part = ''.join(c for c in word if c.isalnum())
            if alnum_part:
                normalized_parts.append(alnum_part)
    
    # Join all parts without spaces
    result = ''.join(normalized_parts)
    
    # If result is empty, return original (might be a word, not a code)
    if not result:
        # Fallback: just remove spaces and hyphens, keep alphanumeric
        result = ''.join(c for c in text if c.isalnum())
    
    return result

def substitute_context_variables(text: str, context: Dict[str, Any]) -> str:
    """Replace context variables in text with actual values."""
    if not text:
        return text
    
    result = text
    # Replace {participant_identity}
    if "{participant_identity}" in result:
        result = result.replace("{participant_identity}", context.get("participant_identity", "unknown"))
    
    # Replace {room_name}
    if "{room_name}" in result:
        result = result.replace("{room_name}", context.get("room_name", "unknown"))
    
    return result

def build_url_with_params(url_template: str, params: Dict[str, Any], url_params: List[str], context: Dict[str, Any], method: str = "GET") -> str:
    """Build URL by replacing path parameters and adding query parameters."""
    url = url_template
    
    # Replace path parameters in URL
    for param_name in url_params:
        param_value = params.get(param_name)
        if param_value is not None:
            # Replace {param_name} in URL path
            url = url.replace(f"{{{param_name}}}", quote(str(param_value), safe=""))
    
    # For GET requests, add all remaining params as query string
    # For POST/PUT/PATCH, query params are only added if explicitly needed
    if method.upper() == "GET" or url_params:
        # Get all params not in url_params
        remaining_params = {k: v for k, v in params.items() if k not in url_params and v is not None}
        if remaining_params:
            query_string = urlencode(remaining_params)
            separator = "&" if "?" in url else "?"
            url = f"{url}{separator}{query_string}"
    
    # Substitute context variables
    url = substitute_context_variables(url, context)
    
    return url

def prepare_headers(headers_template: Dict[str, str], api_key: str, api_key_header: str, api_key_format: str, context: Dict[str, Any]) -> Dict[str, str]:
    """Prepare HTTP headers with API key substitution."""
    headers = {}
    
    # Copy headers_template first
    for key, value in headers_template.items():
        # Replace {api_key} placeholder
        if "{api_key}" in value:
            # Format API key according to format string
            if api_key_format and "{api_key}" in api_key_format:
                formatted_key = api_key_format.replace("{api_key}", api_key)
            else:
                formatted_key = api_key
            value = value.replace("{api_key}", formatted_key)
        
        # Substitute context variables
        value = substitute_context_variables(value, context)
        headers[key] = value
    
    # Ensure API key header is set if not already in headers and api_key is provided
    if api_key and api_key_header and api_key_header not in headers:
        if api_key_format and "{api_key}" in api_key_format:
            headers[api_key_header] = api_key_format.replace("{api_key}", api_key)
        else:
            headers[api_key_header] = api_key
    
    return headers

async def execute_api_tool(tool_config: Dict[str, Any], params: Dict[str, Any], context: Dict[str, Any]) -> str:
    """Execute an API tool call and return formatted response."""
    try:
        url_template = tool_config.get("url", "")
        method = tool_config.get("method", "GET").upper()
        headers_template = tool_config.get("headers", {})
        api_key = tool_config.get("api_key", "")
        api_key_header = tool_config.get("api_key_header", "Authorization")
        api_key_format = tool_config.get("api_key_format", "Bearer {api_key}")
        url_params = tool_config.get("url_params", [])
        body_params = tool_config.get("body_params", [])
        query_params = tool_config.get("query_params", [])  # Explicit query params list
        default_params = tool_config.get("default_params", {})  # Default parameter values
        
        # Merge default params with provided params (provided params take precedence)
        merged_params = {**default_params, **params}
        # Remove None values from merged params
        merged_params = {k: v for k, v in merged_params.items() if v is not None}
        
        # Build URL - pass method to handle GET vs POST query params correctly
        url = build_url_with_params(url_template, merged_params, url_params, context, method)
        
        # Prepare headers
        headers = prepare_headers(headers_template, api_key, api_key_header, api_key_format, context)
        
        # Prepare request body for POST/PUT
        request_body = None
        if method in ["POST", "PUT", "PATCH"]:
            if body_params:
                # Build body from body_params
                body_data = {k: v for k, v in merged_params.items() if k in body_params and v is not None}
            else:
                # Use all params not in url_params as body
                body_data = {k: v for k, v in merged_params.items() if k not in url_params and v is not None}
            
            if body_data:
                request_body = json.dumps(body_data)
                if "Content-Type" not in headers:
                    headers["Content-Type"] = "application/json"
        
        # Make HTTP request
        http_client = get_http_client()
        logger.info(f"Making {method} request to {url} (tool: {tool_config.get('name', 'unknown')}, params: {merged_params})")
        
        response = await http_client.request(
            method=method,
            url=url,
            headers=headers,
            content=request_body
        )
        
        # Handle response - get raw response like curl
        response.raise_for_status()
        response_data = response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text
        
        # Convert response to readable JSON string (same as curl output)
        if isinstance(response_data, (dict, list)):
            response_json = json.dumps(response_data, indent=2, ensure_ascii=False)
        else:
            response_json = str(response_data)
        
        logger.info(f"API tool {tool_config.get('name', 'unknown')} executed successfully. Response: {response_json}")
        
        # Extract all key-value pairs generically (no hardcoded field names)
        def extract_all_fields(data, prefix=""):
            """Recursively extract all fields from response data."""
            fields = []
            if isinstance(data, dict):
                for key, value in data.items():
                    if isinstance(value, (dict, list)):
                        # For nested structures, show the key and extract recursively
                        nested = extract_all_fields(value, f"{prefix}{key}.")
                        fields.extend(nested)
                    else:
                        # For simple values, show key-value pair
                        field_name = f"{prefix}{key}" if prefix else key
                        fields.append(f"{field_name}: {value}")
            elif isinstance(data, list):
                for idx, item in enumerate(data):
                    if isinstance(item, (dict, list)):
                        nested = extract_all_fields(item, f"{prefix}[{idx}].")
                        fields.extend(nested)
                    else:
                        field_name = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
                        fields.append(f"{field_name}: {item}")
            return fields
        
        # Extract all fields from response
        all_fields = extract_all_fields(response_data)
        extracted_info = "\n".join(all_fields) if all_fields else "No fields extracted"
        
        # Build a generic, explicit response message that forces LLM to use the data
        response_message = "\n" + "=" * 80 + "\n"
        response_message += "⚠️ CRITICAL: FUNCTION TOOL RESULT - YOU MUST USE THIS DATA IN YOUR RESPONSE ⚠️\n"
        response_message += "=" * 80 + "\n\n"
        
        response_message += "📊 API RESPONSE DATA (REAL-TIME FROM API):\n"
        response_message += "-" * 80 + "\n"
        response_message += response_json + "\n"
        response_message += "-" * 80 + "\n\n"
        
        if all_fields:
            response_message += "📋 EXTRACTED DATA FIELDS:\n"
            response_message += "-" * 80 + "\n"
            response_message += extracted_info + "\n"
            response_message += "-" * 80 + "\n\n"
        
        response_message += "🚨 MANDATORY REQUIREMENTS FOR YOUR RESPONSE:\n"
        response_message += "-" * 80 + "\n"
        response_message += "1. ✅ YOU MUST INCLUDE the information from the API response above in your answer\n"
        response_message += "2. ✅ YOU MUST MENTION the exact values from the API (statuses, dates, numbers, names)\n"
        response_message += "3. ❌ DO NOT make up, guess, or assume any information not shown above\n"
        response_message += "4. ❌ DO NOT say generic things like 'in transit' if the API says 'Delivered'\n"
        response_message += "5. ✅ READ the API response carefully and use those EXACT values\n"
        response_message += "6. ✅ If the API shows a status field, use that EXACT status in your response\n"
        response_message += "7. ✅ If the API shows a date, use that EXACT date in your response\n"
        response_message += "8. ✅ Answer naturally but ensure ALL key information from the API is included\n"
        response_message += "-" * 80 + "\n\n"
        
        response_message += "💬 YOUR TASK:\n"
        response_message += "   Read the API response data above and answer the customer's question\n"
        response_message += "   using ONLY the information from that API response.\n"
        response_message += "   Make sure to mention the key details (status, dates, numbers, etc.)\n"
        response_message += "   from the API response in your answer.\n\n"
        
        response_message += "=" * 80 + "\n"
        response_message += "⚠️ REMEMBER: Your response MUST include information from the API data above ⚠️\n"
        response_message += "=" * 80 + "\n"
        
        # Log the full function call response that will be sent to LLM
        logger.info(f"[FUNCTION CALL RESPONSE] Tool: {tool_config.get('name', 'unknown')}")
        logger.info(f"[FUNCTION CALL RESPONSE] Full response being sent to LLM:\n{response_message}")
        
        return response_message
        
    except httpx.HTTPStatusError as e:
        error_msg = f"HTTP error {e.response.status_code}"
        try:
            error_body = e.response.json()
            error_msg += f": {json.dumps(error_body)}"
        except:
            error_msg += f": {e.response.text[:200]}"
        logger.error(f"API tool {tool_config.get('name', 'unknown')} failed: {error_msg}")
        return f"I encountered an issue while fetching the information (HTTP {e.response.status_code}). Please politely inform the customer that there was a temporary issue and ask if they would like to try again or if you can help them with something else."
    
    except httpx.RequestError as e:
        error_msg = f"Network error: {str(e)}"
        logger.error(f"API tool {tool_config.get('name', 'unknown')} network error: {error_msg}")
        return f"I'm having trouble connecting to the system right now. Please politely inform the customer about the connection issue and ask if they would like to try again in a moment or if you can help them with something else."
    
    except Exception as e:
        error_msg = f"Unexpected error: {str(e)}"
        logger.error(f"API tool {tool_config.get('name', 'unknown')} error: {error_msg}")
        return f"I encountered an unexpected issue while processing the request. Please politely inform the customer and ask if they would like to try again or if you can help them with something else."

def create_dynamic_api_tool_method(assistant_instance, tool_config: Dict[str, Any], context: Dict[str, Any]):
    """Create a dynamic method on Assistant instance for API tool."""
    import types
    from typing import get_type_hints
    
    tool_name = tool_config.get("name", "unknown_tool")
    tool_description = tool_config.get("description", "API tool")
    parameters_schema = tool_config.get("parameters", {})
    
    # Extract parameter properties for function signature
    param_props = parameters_schema.get("properties", {}) if isinstance(parameters_schema, dict) else {}
    required_params = parameters_schema.get("required", []) if isinstance(parameters_schema, dict) else []
    
    # Build function signature with explicit parameters
    # Create parameter list for function signature
    param_names = list(param_props.keys())
    
    # Create function code dynamically
    # For each parameter, add it to the function signature
    param_signature_parts = []
    param_assignments = []
    
    for param_name in param_names:
        param_info = param_props.get(param_name, {})
        param_type = param_info.get("type", "str")
        
        # Map JSON schema types to Python types
        type_mapping = {
            "string": "str",
            "integer": "int",
            "number": "float",
            "boolean": "bool",
            "array": "list",
            "object": "dict"
        }
        python_type = type_mapping.get(param_type, "str")
        
        # Check if this parameter should be normalized (string types that look like codes/IDs)
        should_normalize = (python_type == "str" and 
                           any(keyword in param_name.lower() for keyword in 
                               ['note', 'number', 'no', 'code', 'id', 'tracking', 'snn', 'pincode', 'shipping']))
        
        # Add type annotation
        if param_name in required_params:
            param_signature_parts.append(f"{param_name}: {python_type}")
            # Required params are always added, normalize if needed
            if should_normalize:
                param_assignments.append(f"    # Normalize transcribed text for {param_name}")
                param_assignments.append(f"    normalized_{param_name} = normalize_transcribed_text({param_name}) if {param_name} else {param_name}")
                param_assignments.append(f"    params['{param_name}'] = normalized_{param_name}")
            else:
                param_assignments.append(f"    params['{param_name}'] = {param_name}")
        else:
            # Optional parameter with default None
            param_signature_parts.append(f"{param_name}: {python_type} = None")
            # Optional params only added if not None, normalize if needed
            param_assignments.append(f"    if {param_name} is not None:")
            if should_normalize:
                param_assignments.append(f"        # Normalize transcribed text for {param_name}")
                param_assignments.append(f"        normalized_{param_name} = normalize_transcribed_text({param_name})")
                param_assignments.append(f"        params['{param_name}'] = normalized_{param_name}")
            else:
                param_assignments.append(f"        params['{param_name}'] = {param_name}")
    
    # Build enhanced description with parameter details
    param_descriptions = []
    for param_name in param_names:
        param_info = param_props.get(param_name, {})
        param_desc = param_info.get("description", "")
        if param_desc:
            param_descriptions.append(f"  {param_name}: {param_desc}")
    
    enhanced_description = tool_description
    if param_descriptions:
        enhanced_description += "\n\nParameters:\n" + "\n".join(param_descriptions)
    
    # Build the function code
    signature = ", ".join(["self", "ctx: RunContext"] + param_signature_parts)
    
    # Build param logging string
    param_log_parts = []
    for param_name in param_names:
        param_log_parts.append(f"'{param_name}=' + str({param_name})")
    param_log_str = " + ', ' + ".join(param_log_parts) if param_log_parts else "'no params'"
    
    # Build the param assignments code block with proper indentation
    param_assignments_code = ""
    if param_assignments:
        param_assignments_code = "\n".join(param_assignments)
    else:
        param_assignments_code = "        # No parameters to assign"
    
    # Build docstring safely - replace triple quotes with a placeholder first
    # Then use json.dumps for proper escaping of all other special characters
    safe_description = enhanced_description.replace('"""', 'TRIPLE_QUOTE_PLACEHOLDER')
    escaped_description_json = json.dumps(safe_description)
    # json.dumps wraps in double quotes - extract the inner escaped string
    if escaped_description_json.startswith('"') and escaped_description_json.endswith('"'):
        escaped_description = escaped_description_json[1:-1]  # Remove outer double quotes
    else:
        escaped_description = escaped_description_json
    
    # Replace placeholder with escaped triple quotes (escaped for triple-quoted string context)
    # In triple-quoted strings, we can't have """, so we use a workaround
    # We'll use single quotes for the docstring if triple quotes are present
    has_triple_quotes = 'TRIPLE_QUOTE_PLACEHOLDER' in escaped_description
    if has_triple_quotes:
        # Use single-quoted triple string to avoid triple quote issues
        escaped_description = escaped_description.replace('TRIPLE_QUOTE_PLACEHOLDER', "'''")
        docstring_delimiter = "'''"
    else:
        escaped_description = escaped_description.replace('TRIPLE_QUOTE_PLACEHOLDER', '\\"\\"\\"')
        docstring_delimiter = '"""'
    
    # Use .format() instead of f-string to avoid escaping issues
    # Build function code with properly escaped description
    function_code = """async def {tool_name}({signature}):
    {docstring_delimiter}{enhanced_description}{docstring_delimiter}
    import logging
    import sys
    logger = logging.getLogger("background-audio")
    logger.info("Function {tool_name} called with params: " + {param_log_str})
    
    # Get reference to the module's global variable
    current_module = sys.modules[__name__]
    
    # Set flag to prevent call ending during API call
    current_module.global_api_call_in_progress = True
    try:
        params = {{}}
{param_assignments_code}
        
        # Add context variables to params if they're referenced
        url_template = tool_config.get("url", "")
        if "{{participant_identity}}" in url_template:
            params["participant_identity"] = context.get("participant_identity", "unknown")
        if "{{room_name}}" in url_template:
            params["room_name"] = context.get("room_name", "unknown")
        
        # Execute the API call
        logger.info("Executing API tool {tool_name} with merged params: " + str(params))
        result = await execute_api_tool(tool_config, params, context)
        logger.info("API tool {tool_name} completed with result length: " + str(len(str(result))))
        logger.info("[FUNCTION CALL RESULT] Tool: {tool_name} - Full result returned to LLM:\n" + str(result))
        return result
    finally:
        # Always clear the flag when done
        current_module.global_api_call_in_progress = False
        logger.info("API call flag cleared for {tool_name}")
""".format(
        tool_name=tool_name,
        signature=signature,
        enhanced_description=escaped_description,
        docstring_delimiter=docstring_delimiter,
        param_log_str=param_log_str,
        param_assignments_code=param_assignments_code
    )
    
    # Create a closure that captures tool_config and context
    def make_api_tool_function():
        # Create a namespace with required imports and variables
        # Import the global variable from the module
        import sys
        current_module = sys.modules[__name__]
        namespace = {
            "RunContext": RunContext,
            "tool_config": tool_config,
            "context": context,
            "execute_api_tool": execute_api_tool,
            "normalize_transcribed_text": normalize_transcribed_text,
            "__name__": __name__,
            "global_api_call_in_progress": getattr(current_module, "global_api_call_in_progress", False),
        }
        
        # Execute the function code
        exec(function_code, namespace)
        api_tool_method = namespace[tool_name]
        
        # Set function metadata
        api_tool_method.__name__ = tool_name
        api_tool_method.__doc__ = tool_description
        
        return api_tool_method
    
    # Create the method
    api_tool_method = make_api_tool_function()
    
    # Apply function_tool decorator
    decorated_method = function_tool(api_tool_method)
    
    # Bind the method to the assistant instance
    bound_method = decorated_method.__get__(assistant_instance, type(assistant_instance))
    
    # Set the method on the instance
    setattr(assistant_instance, tool_name, bound_method)
    
    logger.info(f"Created dynamic API tool method: {tool_name} with parameters: {param_names}")
    return bound_method


def create_dynamic_api_tool(tool_config: Dict[str, Any], context: Dict[str, Any]):
    """Create a LiveKit function_tool from API metadata (raw schema approach)."""

    tool_name = tool_config.get("name", "unknown_tool")
    tool_description = tool_config.get("description", "API tool")
    parameters_schema = tool_config.get("parameters", {})

    raw_schema = {
        "type": "function",
        "name": tool_name,
        "description": tool_description,
        "parameters": parameters_schema if isinstance(parameters_schema, dict) else {
            "type": "object",
            "properties": {},
            "required": []
        },
    }

    async def api_tool_handler(raw_arguments: Dict[str, Any], run_ctx: RunContext) -> str:
        """Handler for the dynamic API tool (follows LiveKit docs)."""
        import sys

        logger.info(f"[API TOOL] {tool_name} called with raw arguments: {raw_arguments}")
        current_module = sys.modules[__name__]
        current_module.global_api_call_in_progress = True

        try:
            params: Dict[str, Any] = {}
            param_props = parameters_schema.get("properties", {}) if isinstance(parameters_schema, dict) else {}

            for param_name, param_value in raw_arguments.items():
                if param_value is None:
                    continue

                param_info = param_props.get(param_name, {})
                param_type = param_info.get("type", "string")
                normalize_candidate = (
                    param_type == "string"
                    and isinstance(param_value, str)
                    and any(keyword in param_name.lower() for keyword in ["note", "number", "no", "code", "id", "tracking", "snn", "pincode", "shipping"])
                )

                if normalize_candidate:
                    normalized_value = normalize_transcribed_text(param_value)
                    logger.info(f"[API TOOL] Normalized {param_name}: '{param_value}' -> '{normalized_value}'")
                    params[param_name] = normalized_value
                else:
                    params[param_name] = param_value

            url_template = tool_config.get("url", "")
            if "{participant_identity}" in url_template:
                params["participant_identity"] = context.get("participant_identity", "unknown")
            if "{room_name}" in url_template:
                params["room_name"] = context.get("room_name", "unknown")

            logger.info(f"[API TOOL] Executing {tool_name} with params: {params}")
            result = await execute_api_tool(tool_config, params, context)
            logger.info(f"[API TOOL] {tool_name} completed with result length: {len(str(result))}")
            logger.info(f"[FUNCTION CALL RESULT] Tool: {tool_name} - Full result returned to LLM:\n{result}")
            return result

        finally:
            current_module.global_api_call_in_progress = False
            logger.info(f"[API TOOL] API call flag cleared for {tool_name}")

    api_tool = function_tool(
        api_tool_handler,
        raw_schema=raw_schema,
        name=tool_name,
        description=tool_description,
    )

    logger.info(f"[API TOOL] Created LiveKit raw-schema tool: {tool_name}")
    return api_tool

# Database configuration
DB_CONFIG = {
    "host": "tabbly-database-1.c5ig84g6sev3.ap-south-1.rds.amazonaws.com",
    "user": "u623628906root",
    "password": "Manav2001",
    "database": "u623628906_automation",
    "port": 3306,
}

# Create recordings directory
RECORDINGS_DIR = os.getenv("RECORDINGS_DIR", "/home/appuser/recordings")
if not os.path.exists(RECORDINGS_DIR):
    os.makedirs(RECORDINGS_DIR)
    logger.info(f"Created recordings directory: {RECORDINGS_DIR}")

class AudioRecorder:
    def __init__(self, recordings_dir):
        self.recordings_dir = recordings_dir
        self.recording_tasks = {}
        self.wav_files = {}
        self.tracks = {}  # Store tracks by identifier
        self.recording_started = False
        self.start_time = None
        self.frame_buffers = {}  # Buffer to store audio frames with timestamps
        self.is_recording = True
        self.call_log_sent = {}  # Track if call log was sent per participant
        self.s3_bucket = "tabblyrecordings"  # S3 bucket name
        
        # Audio quality settings for smaller file size
        self.sample_rate = 16000  # Reduced from 48000 to 16000
        self.sample_width = 1     # Reduced from 2 to 1 (8-bit instead of 16-bit)
        self.channels = 1         # Mono audio
        
        self._closed_files = set()  # Track files that have been closed
        
    async def record_audio_stream(self, track: rtc.Track, filename: str):
        try:
            logger.info(f"Starting audio recording for {filename}...")
            audio_stream = rtc.AudioStream(track)
            
            wf = wave.open(filename, 'wb')
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.sample_width)
            wf.setframerate(self.sample_rate)
            self.wav_files[filename] = wf
            
            # Initialize frame buffer for this track
            self.frame_buffers[filename] = []
            
            while self.is_recording:
                async for event in audio_stream:
                    if not event.frame or not event.frame.data or not self.is_recording:
                        continue
                    try:
                        # Store frame with timestamp relative to global start time
                        timestamp = asyncio.get_event_loop().time() - self.start_time
                        
                        # Convert audio data to lower quality
                        audio_data = np.frombuffer(event.frame.data, dtype=np.int16)
                        # Resample to lower sample rate
                        audio_data = self._resample_audio(audio_data, event.frame.sample_rate, self.sample_rate)
                        # Convert to 8-bit
                        audio_data = self._convert_to_8bit(audio_data)
                        
                        self.frame_buffers[filename].append((timestamp, audio_data.tobytes()))
                        
                        # Process buffered frames if we have enough data
                        if len(self.frame_buffers[filename]) >= 100:  # Process every 100 frames
                            self._process_frame_buffer(filename)
                            
                    except Exception as e:
                        logger.error(f"Error processing audio frame: {str(e)}")
                        
        except Exception as e:
            logger.error(f"Error in audio recording stream: {str(e)}")
        finally:
            # Process any remaining frames
            if filename in self.frame_buffers:
                self._process_frame_buffer(filename, final=True)
            
            if filename in self.wav_files:
                self.wav_files[filename].close()
                self._closed_files.add(filename)
                del self.wav_files[filename]
            logger.info(f"Finished recording {filename}")
    
    def _resample_audio(self, audio_data, original_rate, target_rate):
        """Resample audio data to target sample rate."""
        if original_rate == target_rate:
            return audio_data
            
        # Calculate number of samples in resampled audio
        duration = len(audio_data) / original_rate
        new_length = int(duration * target_rate)
        
        # Simple linear interpolation for resampling
        indices = np.linspace(0, len(audio_data) - 1, new_length)
        return np.interp(indices, np.arange(len(audio_data)), audio_data)
    
    def _convert_to_8bit(self, audio_data):
        """Convert 16-bit audio to 8-bit."""
        # Normalize to 0-255 range
        normalized = (audio_data + 32768) / 65535
        return (normalized * 255).astype(np.uint8)
    
    def _process_frame_buffer(self, filename: str, final: bool = False):
        """Process buffered frames and write them to WAV file in correct order."""
        if filename in self._closed_files:
            self.frame_buffers[filename] = []
            return
        if not self.frame_buffers[filename]:
            return
            
        # Sort frames by timestamp to ensure proper ordering
        sorted_frames = sorted(self.frame_buffers[filename], key=lambda x: x[0])
        
        # Write frames to WAV file
        for _, frame_data in sorted_frames:
            try:
                if filename in self._closed_files or filename not in self.wav_files:
                    break
                self.wav_files[filename].writeframes(frame_data)
            except Exception as e:
                logger.error(f"Error writing frame to WAV file: {str(e)}")
                break
        
        # Clear buffer unless this is the final processing
        if not final:
            self.frame_buffers[filename] = []
            
    async def _start_recordings(self):
        """Start all recording tasks together with synchronized timing."""
        if len(self.tracks) >= 2:  # Wait until we have both agent and participant tracks
            logger.info("Starting synchronized recording for all tracks")
            self.recording_started = True
            self.start_time = asyncio.get_event_loop().time()  # Set global start time
            self.is_recording = True
            
            # Get participant identity from participant track
            participant_identity = None
            for identifier, track_info in self.tracks.items():
                if not track_info["is_agent"]:
                    participant_identity = identifier
                    break
            
            if not participant_identity:
                logger.warning("No participant identity found, using default")
                participant_identity = "unknown"
            
            # Start all recording tasks simultaneously
            tasks = []
            for identifier, track_info in self.tracks.items():
                if track_info["is_agent"]:
                    # Agent track: participant-agent-{participant_identity}.wav
                    filename = os.path.join(self.recordings_dir, f"participant-agent-{participant_identity}.wav")
                else:
                    # Participant track: participant-{participant_identity}.wav
                    filename = os.path.join(self.recordings_dir, f"participant-{participant_identity}.wav")
                
                task = asyncio.create_task(self.record_audio_stream(track_info["track"], filename))
                self.recording_tasks[identifier] = task
                tasks.append(task)
                logger.info(f"Started recording task for {filename}")
            
            # Wait for all recording tasks to complete
            await asyncio.gather(*tasks)

    def start_recording(self, track: rtc.Track, identifier: str, is_agent: bool = False):
        """Store the track and start recording if we have both tracks."""
        prefix = "agent" if is_agent else "participant"
        logger.info(f"Registering {prefix} track for {identifier}")
        
        # Store the track information
        self.tracks[identifier] = {
            "track": track,
            "is_agent": is_agent
        }
        
        # If we already have both tracks, start recording
        if len(self.tracks) >= 2 and not self.recording_started:
            asyncio.create_task(self._start_recordings())
        
    def stop_recording(self, identifier: str):
        if identifier in self.recording_tasks:
            logger.info(f"Stopping recording for {identifier}")
            self.is_recording = False
            try:
                if not self.call_log_sent.get(identifier):
                    logger.info(f"stop_recording: Triggering call log for {identifier}")
                    self.call_log_sent[identifier] = True
                    # --- Remove SQL update logic from here ---
                    # Now handled in write_transcript_to_s3
            except Exception as e:
                logger.error(f"Error in stop_recording: {str(e)}")
            
            # Get participant identity for file naming
            participant_identity = identifier
            # Upload participant-{participant_identity}.wav and participant-agent-{participant_identity}.wav
            bucket_name = self.s3_bucket
            for fname in [f"participant-{participant_identity}.wav", f"participant-agent-{participant_identity}.wav"]:
                file_path = os.path.join(self.recordings_dir, fname)
                if os.path.exists(file_path):
                    self.upload_file_to_s3(file_path, bucket_name)

    def upload_file_to_s3(self, file_path, bucket, object_name=None):
        """Upload a file to an S3 bucket."""
        s3_client = get_s3_client()
        if object_name is None:
            object_name = os.path.basename(file_path)
        try:
            s3_client.upload_file(file_path, bucket, object_name)
            logger.info(f"Uploaded {file_path} to s3://{bucket}/{object_name}")
            
            # Check if this is an agent audio track and mark call_ended=yes
            if "participant-agent-" in object_name:
                # Extract participant identity from the filename
                # Handle format: participant-agent-{participant_identity}.wav
                base_name = os.path.splitext(object_name)[0]  # Remove .wav extension
                participant_identity = base_name.replace("participant-agent-", "")
                
                logger.info(f"Extracted participant_identity: {participant_identity} from filename: {object_name}")
                logger.info(f"Marked call_ended=yes for participant_identity: {participant_identity} after agent audio upload")
            
            return True
        except ClientError as e:
            logger.error(f"Failed to upload {file_path} to S3: {e}")
            return False

    def cleanup(self):
        # Stop all recordings
        self.is_recording = False
        
        # Process any remaining frames in buffers
        for filename in list(self.frame_buffers.keys()):
            self._process_frame_buffer(filename, final=True)
            
        # Close all WAV files
        for filename, wf in self.wav_files.items():
            try:
                wf.close()
                self._closed_files.add(filename)
            except Exception as e:
                logger.error(f"Error closing WAV file {filename}: {str(e)}")
        
        # Upload all recordings to S3
        bucket_name = self.s3_bucket
        # Get participant identity from tracks
        participant_identity = None
        for identifier, track_info in self.tracks.items():
            if not track_info["is_agent"]:
                participant_identity = identifier
                break
        
        if participant_identity:
            # Upload participant-{participant_identity}.wav and participant-agent-{participant_identity}.wav
            for fname in [f"participant-{participant_identity}.wav", f"participant-agent-{participant_identity}.wav"]:
                file_path = os.path.join(self.recordings_dir, fname)
                if os.path.exists(file_path):
                    self.upload_file_to_s3(file_path, bucket_name)
        
        # Clear all data structures
        self.wav_files.clear()
        for task in self.recording_tasks.values():
            task.cancel()
        self.recording_tasks.clear()
        self.tracks.clear()
        self.recording_started = False
        self.frame_buffers.clear()
        self.start_time = None
        self.call_log_sent.clear()
        self._closed_files.clear()


class Assistant(Agent):
    def __init__(self, instructions: str = None, tools: Optional[List[Any]] = None) -> None:
        # Use provided instructions or fall back to default
        default_instructions = """You are a helpful voice AI assistant. You have the ability to end calls when conversations naturally conclude. When you determine a conversation has reached its natural end (user says goodbye, thanks you, or the conversation is complete), you can call the end_call method to gracefully end the call.

IMPORTANT: When you call a function tool and receive a response, you MUST use that response data in your answer to the customer. Do not ignore function tool results or make up information. Always incorporate the actual data from function tool responses into your responses."""
        
        # If custom instructions are provided, append the function tool instruction
        if instructions:
            instructions = instructions + "\n\nIMPORTANT: When you call a function tool and receive a response, you MUST use that response data in your answer to the customer. Do not ignore function tool results or make up information. Always incorporate the actual data from function tool responses into your responses."
        
        super().__init__(instructions=instructions if instructions else default_instructions, tools=tools)

    def _normalize_tts_text(self, text: str) -> str:
        """Normalize text before TTS.
        - Replace Roman 'hai' (any case) with lowercase 'hain'
        - Replace Roman 'kai' (any case) with 'bohot'
        - Replace Devanagari 'है' with 'हैं'
        - Remove asterisks (*) completely
        - Collapse multiple spaces
        """
        if not isinstance(text, str) or not text:
            return text

        original_text = text

        result = text


        # Roman: replace any-case 'hai' token (including spaced forms like 'h ai', 'h\u00A0ai') with lowercase 'hain'
        # Use explicit ASCII letter boundaries and allow optional normal/nbsp spaces between letters
        result = re.sub(r"(?i)(?<![A-Za-z])h[\s\u00A0]*a[\s\u00A0]*i+(?![A-Za-z])", "hain", result)

        # Ensure spaces around the converted 'hain' if glued to letters
        # Add space before if previous char is a Roman letter
        result = re.sub(r"(?i)(?<=[A-Za-z])hain", " hain", result)
        # Add space after if next char is a Roman letter
        result = re.sub(r"(?i)hain(?=[A-Za-z])", "hain ", result)

        result = re.sub(r"(?i)(?<![A-Za-z])aap(?![A-Za-z])", "", result)

        # Roman: convert standalone 'kai' to 'bohot' (any case)
        result = re.sub(r"(?i)(?<![A-Za-z])kai(?![A-Za-z])", "bohot", result)
        # Ensure spaces around 'bohot' token if glued to letters
        result = re.sub(r"(?i)(?<=[A-Za-z])bohot", " bohot", result)
        result = re.sub(r"(?i)bohot(?=[A-Za-z])", "bohot ", result)

        # Roman: convert standalone 'ke' to 'k' (any case), but do not affect words like 'keep'
        # Match only when 'ke' is a standalone token (not adjacent to Roman letters)
        result = re.sub(r"(?i)(?<![A-Za-z])ke(?![A-Za-z])", "ki", result)

        # Remove all asterisks completely
        result = re.sub(r"\*+", "", result)

        # Ensure spaces around Devanagari 'हैं' if glued to Devanagari letters
        result = re.sub(r"(?<=[\u0900-\u097F])हैं", " हैं", result)
        result = re.sub(r"हैं(?=[\u0900-\u097F])", "हैं ", result)

        # Collapse multiple spaces but DO NOT strip leading/trailing spaces, to avoid gluing
        # streamed chunks together when TTS consumes them.
        result = re.sub(r"\s{2,}", " ", result)

        # Preserve original leading/trailing whitespace presence
        had_leading_ws = bool(re.match(r"^\s", original_text))
        had_trailing_ws = bool(re.search(r"\s$", original_text))
        if had_leading_ws and not result.startswith(" "):
            result = " " + result
        if had_trailing_ws and not result.endswith(" "):
            result = result + " "

        if result != original_text:
            logger.info(f"Text normalized: '{original_text}' -> '{result}'")

        return result

    async def say(self, text: str, **kwargs):
        """Override say method to modify text before TTS"""
        # Normalize utterance text before TTS
        modified_text = self._normalize_tts_text(text)
        
        # Call the parent say method with modified text
        return await super().say(modified_text, **kwargs)
    
    async def generate_reply(self, instructions: str = None, **kwargs):
        """Override generate_reply to ensure all generated text is normalized"""
        # Call the parent generate_reply method
        result = await super().generate_reply(instructions=instructions, **kwargs)
        
        # If the result contains text that needs to be spoken, it will go through the say method
        # which will automatically normalize it
        return result


    async def llm_node(self, chat_ctx, tools, model_settings=None):
        """Wrap base LLM stream and normalize each chunk's content before TTS.
        Does not access self.llm directly to maintain compatibility with framework.
        """
        base_stream = super().llm_node(chat_ctx=chat_ctx, tools=tools, model_settings=model_settings)

        async def _normalized_stream():
            async for chunk in base_stream:
                if chunk is None:
                    continue
                content = None
                if hasattr(chunk, 'delta') and hasattr(chunk.delta, 'content'):
                    content = chunk.delta.content
                elif hasattr(chunk, 'content'):
                    content = chunk.content

                if content is None:
                    yield chunk
                    continue

                processed = self._normalize_tts_text(content)
                if processed != content:
                    if hasattr(chunk, 'delta') and hasattr(chunk.delta, 'content'):
                        chunk.delta.content = processed
                    elif hasattr(chunk, 'content'):
                        chunk.content = processed
                yield chunk

        return _normalized_stream()


    # to hang up the call as part of a function call
    @function_tool
    async def end_call(self, ctx: RunContext):
        """Called when the user wants to end the call"""
        try:
            global global_call_ending
            if global_call_ending:
                return "Call end already in progress"
            global_call_ending = True
            # Get the job context to access room and participant information
            job_ctx = get_job_context()
            if job_ctx is None:
                logger.error("No job context available for end_call")
                return "Error: No job context available"
            
            # Get participant identity using the proper method
            participant_identity = "unknown"
            try:
                participant = await job_ctx.wait_for_participant()
                participant_identity = participant.identity if participant and hasattr(participant, 'identity') else "unknown"
            except Exception as e:
                logger.warning(f"Could not get participant identity: {e}, using global value")
                participant_identity = global_participant_identity
            
            logger.info(f"LLM decided to end call for participant: {participant_identity}")
            
            # Generate a friendly closing message before ending the call
            try:
                await ctx.session.generate_reply(
                    instructions="Close the call by saying thank you, bye",
                )
                logger.info("Generated friendly closing message before ending call")
            except Exception as e:
                logger.error(f"Error generating closing message: {str(e)}")
            
            # Stop all recordings if audio recorder is available
            if global_audio_recorder is not None:
                for identifier in list(global_audio_recorder.tracks.keys()):
                    global_audio_recorder.stop_recording(identifier)
                
                # Wait for recordings to be processed
                await asyncio.sleep(2)
                
                # Perform cleanup
                try:
                    global_audio_recorder.cleanup()
                    logger.info("Audio recorder cleanup completed for LLM-initiated end_call")
                except Exception as e:
                    logger.error(f"Error during audio recorder cleanup for end_call: {str(e)}")
            else:
                logger.warning("Global audio recorder is None, skipping audio cleanup")
            
            # let the agent finish speaking
            current_speech = ctx.session.current_speech
            if current_speech:
                await current_speech.wait_for_playout()

            # Use the proper hangup_call function
            await hangup_call()
            
            return "Call ended successfully by LLM decision"
        except Exception as e:
            logger.error(f"Error ending call: {str(e)}")
            return f"Error ending call: {str(e)}"


async def entrypoint(ctx: agents.JobContext):
    # Parse metadata to get agent instructions, LLM provider/model, TTS library, TTS voice, and custom first line
    # STT is handled by Deepgram or Sarvam providers only
    agent_instructions = None
    llm_provider = None
    llm_model = None
    tts_voice_id = "b934140d-286a-4486-b4f6-5bbc6ff60b13"  # Default voice ID
    tts_library = "speechify"  # Default TTS library
    custom_first_line = "Hello. How can I help you today?"  # Default first line
    smart_interruptions = "no"  # Default smart_interruptions setting
    stt_provider = "deepgram"  # Default STT provider (changed from openai to deepgram)
    
    # STT configuration variables
    stt_language = "hi-IN"  # Default STT language for Sarvam
    stt_model = "saarika:v2.5"  # Default STT model for Sarvam
    deepgram_language = "hi"  # Default Deepgram language
    assemblyai_language = "en"  # Default AssemblyAI language
    soniox_language = "en"  # Default Soniox language
    soniox_model = "stt-rt-v3"  # Default Soniox model
    soniox_language_hints = None  # Default Soniox language hints (will be constructed from language if not provided)
    
    # TTS configuration variables
    tts_language = "hi-IN"  # Default TTS language for Sarvam
    tts_model = "eleven_turbo_v2_5"  # Default ElevenLabs model
    tts_language_from_metadata = False  # Track if tts_language was explicitly provided
    
    # Call auto-end configuration
    call_end_auto_minutes = 60  # Default to 60 minutes if not provided
    
    try:
        if ctx.job.metadata:
            metadata = json.loads(ctx.job.metadata)
            logger.info(f"Raw metadata received: {metadata}")
            agent_instructions = metadata.get("prompt_text")
            llm_provider = metadata.get("llm_provider", None)
            llm_model = metadata.get("llm_model", None)
            tts_voice_id = metadata.get("use_tts_voice", tts_voice_id)  # Use provided voice or default
            tts_library = metadata.get("tts_library", tts_library)  # Use provided TTS library or default
            custom_first_line = metadata.get("custom_first_line", custom_first_line)  # Use provided first line or default
            smart_interruptions = metadata.get("smart_interruptions", smart_interruptions)  # Use provided smart_interruptions or default
            stt_provider = metadata.get("stt_provider", stt_provider)  # Use provided STT provider or default
            # Ensure stt_provider is lowercase for consistent comparison
            stt_provider = stt_provider.lower() if stt_provider else "deepgram"
            logger.info(f"Raw stt_provider from metadata: {stt_provider}")
            
            # Parse STT-specific configuration from metadata
            stt_language = metadata.get("stt_language", stt_language)  # Use provided STT language or default
            stt_model = metadata.get("stt_model", stt_model)  # Use provided STT model or default
            deepgram_language = metadata.get("deepgram_language", deepgram_language)  # Use provided Deepgram language or default
            assemblyai_language = metadata.get("assemblyai_language", assemblyai_language)  # Use provided AssemblyAI language or default
            # Get soniox_language from metadata - may be comma-separated
            soniox_language_raw = metadata.get("soniox_language", soniox_language)
            soniox_model = metadata.get("soniox_model", soniox_model)  # Use provided Soniox model or default
            # Get language_hints from metadata if provided, otherwise will be constructed from soniox_language
            soniox_language_hints = metadata.get("soniox_language_hints", None)  # Optional: explicit language hints
            
            # Parse soniox_language if it contains commas (e.g., "hi,en,gu")
            if isinstance(soniox_language_raw, str) and "," in soniox_language_raw:
                # Parse comma-separated languages
                languages = [lang.strip().lower() for lang in soniox_language_raw.split(",") if lang.strip()]
                if languages:
                    soniox_language = languages[0]  # Use first language as primary
                    # If soniox_language_hints not explicitly provided, use the parsed languages
                    if soniox_language_hints is None:
                        soniox_language_hints = languages
            else:
                soniox_language = soniox_language_raw.lower() if soniox_language_raw else "en"
            
            # Parse soniox_language_hints if it's a string (comma-separated)
            if isinstance(soniox_language_hints, str) and "," in soniox_language_hints:
                soniox_language_hints = [lang.strip().lower() for lang in soniox_language_hints.split(",") if lang.strip()]
            
            # If stt_language is provided and no assemblyai_language, use stt_language for AssemblyAI
            if "assemblyai_language" not in metadata and "stt_language" in metadata:
                # Extract language code (2-letter) from stt_language if in "xx-XX" format
                stt_lang_from_metadata = metadata.get("stt_language", stt_language)
                if "-" in stt_lang_from_metadata:
                    assemblyai_language = stt_lang_from_metadata.split("-")[0].lower()
                else:
                    assemblyai_language = stt_lang_from_metadata.lower() if stt_lang_from_metadata else "en"
            
            # If stt_provider is Soniox, check for comma-separated languages in stt_language
            # Only process stt_language if soniox_language_hints is still None (not set from soniox_language parsing above)
            if stt_provider and stt_provider.lower() == "soniox" and "stt_language" in metadata and soniox_language_hints is None:
                stt_lang_from_metadata = metadata.get("stt_language", stt_language)
                # Check if stt_language contains comma-separated languages (e.g., "en,hi,gu" or "hi,en,gu-IN")
                if "," in stt_lang_from_metadata:
                    # Parse comma-separated languages, handling formats like "hi,en,gu-IN"
                    # Split by comma first, then extract language codes (remove region codes like "-IN")
                    languages = []
                    for lang_part in stt_lang_from_metadata.split(","):
                        lang_part = lang_part.strip()
                        if "-" in lang_part:
                            # Extract language code before the dash (e.g., "hi-IN" -> "hi")
                            lang_code = lang_part.split("-")[0].lower()
                        else:
                            lang_code = lang_part.lower()
                        if lang_code and lang_code not in languages:
                            languages.append(lang_code)
                    
                    if languages:
                        # Use the first language as the primary soniox_language if not already set from metadata
                        if not isinstance(soniox_language_raw, str) or "," not in soniox_language_raw:
                            soniox_language = languages[0]
                        # Use the parsed languages as language_hints
                        soniox_language_hints = languages
            
            # If stt_language is provided and soniox_language not set from metadata, use stt_language for Soniox
            if (not isinstance(soniox_language_raw, str) or "," not in soniox_language_raw) and "stt_language" in metadata:
                # Extract language code (2-letter) from stt_language if in "xx-XX" format
                stt_lang_from_metadata = metadata.get("stt_language", stt_language)
                # Skip if already processed as comma-separated languages above
                if "," not in stt_lang_from_metadata:
                    if "-" in stt_lang_from_metadata:
                        soniox_language = stt_lang_from_metadata.split("-")[0].lower()
                    else:
                        soniox_language = stt_lang_from_metadata.lower() if stt_lang_from_metadata else "en"
            
            # Parse TTS-specific configuration from metadata
            if "tts_language" in metadata:
                tts_language = metadata.get("tts_language", tts_language)
                tts_language_from_metadata = True
            tts_model = metadata.get("tts_model", tts_model)  # Optional ElevenLabs model
            
            logger.info(f"STT configuration from metadata: language={stt_language}, model={stt_model}, deepgram_language={deepgram_language}, assemblyai_language={assemblyai_language}, soniox_language={soniox_language}, soniox_model={soniox_model}, soniox_language_hints={soniox_language_hints}")
            logger.info(f"TTS configuration from metadata: language={tts_language}")
            
            # Parse boost_keywords from metadata
            boost_keywords_str = metadata.get("boost_keywords", "")
            boost_keywords = []
            if boost_keywords_str and boost_keywords_str.strip():
                # Split by comma and create tuples with boost value 2.0
                keywords_list = [keyword.strip() for keyword in boost_keywords_str.split(",") if keyword.strip()]
                boost_keywords = [(keyword, 2.0) for keyword in keywords_list]
                logger.info(f"Parsed boost keywords: {boost_keywords}")
            else:
                logger.info("No boost keywords provided in metadata")
            
            # Parse api_tools from metadata
            api_tools_config = metadata.get("api_tools", [])
            # Handle both single object and array formats
            if api_tools_config is None:
                api_tools_config = []
            elif isinstance(api_tools_config, dict):
                # If it's a single tool object, wrap it in an array
                api_tools_config = [api_tools_config]
                logger.info("api_tools was a single object, converted to array")
            elif not isinstance(api_tools_config, list):
                # If it's neither dict nor list, try to parse as JSON string
                if isinstance(api_tools_config, str):
                    try:
                        parsed = json.loads(api_tools_config)
                        if isinstance(parsed, dict):
                            api_tools_config = [parsed]
                        elif isinstance(parsed, list):
                            api_tools_config = parsed
                        else:
                            api_tools_config = []
                    except json.JSONDecodeError:
                        api_tools_config = []
                else:
                    api_tools_config = []
            logger.info(f"Found {len(api_tools_config)} API tool(s) in metadata")
            
            logger.info(f"Loaded agent instructions from metadata: {agent_instructions[:100] if agent_instructions else 'None'}...")
            logger.info(f"Using TTS library from metadata: {tts_library}")
            logger.info(f"Using TTS voice ID from metadata: {tts_voice_id}")
            logger.info(f"Using custom first line from metadata: {custom_first_line}")
            logger.info(f"Using smart_interruptions from metadata: {smart_interruptions}")
            logger.info(f"Using stt_provider: {stt_provider}")
            
            # Parse call_end_auto_minutes from metadata
            call_end_auto_minutes_raw = metadata.get("call_end_auto_minutes")
            if call_end_auto_minutes_raw is not None:
                try:
                    call_end_auto_minutes = int(call_end_auto_minutes_raw)
                    if call_end_auto_minutes <= 0:
                        call_end_auto_minutes = 60  # Default to 60 if invalid value
                        logger.warning(f"Invalid call_end_auto_minutes value, defaulting to 60")
                    else:
                        logger.info(f"Using call_end_auto_minutes from metadata: {call_end_auto_minutes} minutes")
                except (ValueError, TypeError):
                    call_end_auto_minutes = 60  # Default to 60 if conversion fails
                    logger.warning(f"Failed to parse call_end_auto_minutes, defaulting to 60")
            else:
                logger.info(f"No call_end_auto_minutes in metadata, using default: {call_end_auto_minutes} minutes")
        else:
            logger.warning("No metadata provided, using default instructions, voice, STT settings, and first line")
            boost_keywords = []  # Default empty list if no metadata
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse metadata JSON: {e}")
        boost_keywords = []  # Default empty list on error
        api_tools_config = []  # Default empty list on error
    except Exception as e:
        logger.error(f"Error parsing metadata: {e}")
        boost_keywords = []  # Default empty list on error
        api_tools_config = []  # Default empty list on error
    
    # Initialize audio recorder
    global global_audio_recorder
    global_audio_recorder = AudioRecorder(RECORDINGS_DIR)
    
    # Build context for API tools (will be updated when participant identity is known)
    api_tools_context = {
        "participant_identity": "unknown",  # Will be updated later
        "room_name": ctx.room.name if ctx.room else "unknown"
    }
    
    dynamic_api_tools: List[Any] = []
    
    # Register dynamic API tools if any are configured
    if api_tools_config:
        logger.info(f"Registering {len(api_tools_config)} API tool(s) with Assistant")
        for tool_config in api_tools_config:
            try:
                if not isinstance(tool_config, dict):
                    logger.warning(f"Invalid tool config (not a dict): {tool_config}")
                    continue
                
                tool_name = tool_config.get("name")
                if not tool_name:
                    logger.warning(f"Tool config missing 'name' field: {tool_config}")
                    continue
                
                # Validate required fields
                required_fields = ["url", "method"]
                missing_fields = [field for field in required_fields if not tool_config.get(field)]
                if missing_fields:
                    logger.warning(f"Tool '{tool_name}' missing required fields: {missing_fields}")
                    continue
                
                # api_key is optional (can be empty string for APIs that don't require authentication)
                if "api_key" not in tool_config:
                    tool_config["api_key"] = ""
                    logger.info(f"Tool '{tool_name}' has no api_key, using empty string")
                
                tool = create_dynamic_api_tool(tool_config, api_tools_context)
                dynamic_api_tools.append(tool)
                logger.info(f"Successfully prepared API tool: {tool_name}")
                
            except Exception as e:
                logger.error(f"Failed to register API tool {tool_config.get('name', 'unknown')}: {e}")
    else:
        logger.info("No API tools configured in metadata")

    # Create assistant with instructions and prepared tools
    assistant = Assistant(
        instructions=agent_instructions,
        tools=dynamic_api_tools if dynamic_api_tools else None,
    )
    
    # Configure TTS based on the library specified in metadata
    if tts_library.lower() == "inworld":
        tts_config = inworld.TTS(voice=tts_voice_id)
    elif tts_library.lower() == "cartesia":
        tts_config = cartesia.TTS(
            api_key="sk_car_e8DW1VfT98MZDz5H92jxhs",
            model="sonic-2-2025-04-16",
            voice=tts_voice_id,
        )
    elif tts_library.lower() == "elevenlabs":
        # ElevenLabs TTS configuration (static API key, dynamic voice id)
        # Validate/provide a safe default voice for ElevenLabs
        voice_to_use = tts_voice_id
        try:
            # ElevenLabs voice IDs are typically base62-like without hyphens; fall back if suspicious
            if not isinstance(voice_to_use, str) or "-" in voice_to_use or len(voice_to_use) < 10:
                voice_to_use = "EXAVITQu4vr4xnSDxMaL"  # ElevenLabs default voice
        except Exception:
            voice_to_use = "EXAVITQu4vr4xnSDxMaL"

        # Normalize language (expects ISO-639-1 like "en")
        eleven_language = None
        try:
            if tts_language and isinstance(tts_language, str):
                eleven_language = tts_language.split("-")[0].lower()
        except Exception:
            eleven_language = None

        # Always use ElevenLabs turbo model as requested
        model_to_use = "eleven_turbo_v2_5"

        # Use provided static ElevenLabs API key
        eleven_api_key = "sk_990e3715b26830f59905f5312472f3176e0f490bf35f8d59"

        kwargs = {
            "api_key": eleven_api_key,
            "model": model_to_use,
            "voice_id": voice_to_use,
            "streaming_latency": 3,
            "enable_ssml_parsing": False,
        }
        if eleven_language:
            kwargs["language"] = eleven_language

        tts_config = elevenlabs.TTS(**kwargs)
        logger.info(f"ElevenLabs configured with model={model_to_use}, voice_id={voice_to_use}, language={eleven_language or 'auto'}")
    elif tts_library.lower() == "sarvam":
        tts_config = sarvam.TTS(
            model="bulbul:v2",
            target_language_code=tts_language, # Use the language from metadata
            speaker=tts_voice_id,
            enable_preprocessing=True,
            api_key="sk_ulxiujru_u6mJruLSnrxDSyuili7ZkpHI",
        )
    elif tts_library.lower() == "smallest":
        # Configure smallestai TTS with StreamAdapter similar to the example
        smallest_tts = tts.StreamAdapter(
            tts=smallestai.TTS(voice_id=tts_voice_id, model="lightning-v2", language=tts_language, api_key="sk_bdca8771c591f76e23cc7ad33426b8ad"),
            sentence_tokenizer=tokenize.basic.SentenceTokenizer(),
        )
        tts_config = smallest_tts
    else:  # Default to speechify - using streaming API with StreamAdapter
        # Configure Speechify TTS with required API key and streaming endpoint
        # Since Speechify plugin has streaming=False, we wrap it with StreamAdapter
        # to enable incremental chunked playback for streaming-like behavior
        speechify_tts = speechify.TTS(
            model="simba-multilingual",
            language=tts_language,
            voice_id=tts_voice_id,
            api_key=os.getenv("SPEECHIFY_API_KEY"),  # Required: from env var or pass directly
        )
        # Wrap with StreamAdapter for incremental sentence-by-sentence playback
        # This provides streaming-like behavior even though underlying TTS uses ChunkedStream
        tts_config = tts.StreamAdapter(
            tts=speechify_tts,
            sentence_tokenizer=tokenize.basic.SentenceTokenizer(),
        )
    
    # Choose STT provider based on stt_provider
    # Ensure stt_provider is a clean string for comparison
    if stt_provider:
        stt_provider = str(stt_provider).strip().lower()
    else:
        stt_provider = "deepgram"
    
    logger.info(f"STT provider selection: stt_provider='{stt_provider}'")
    logger.info(f"STT provider type: {type(stt_provider)}, value: '{stt_provider}'")
    logger.info(f"STT provider comparison checks: deepgram={stt_provider == 'deepgram'}, sarvam={stt_provider == 'sarvam'}, assemblyai={stt_provider == 'assemblyai'}, soniox={stt_provider == 'soniox'}")
    
    if stt_provider == "deepgram":
        stt_instance = deepgram.STT(
            model="nova-2",
            language=deepgram_language, # Use the language from metadata
            keywords=boost_keywords,
            api_key="f7a9b9b316e2ec5826f8ffc063d097013ee5de84",
        )
        logger.info("Using Deepgram STT provider")
    elif stt_provider == "sarvam":
        logger.info("Sarvam STT provider detected - initializing Sarvam STT")
        stt_instance = sarvam.STT(
            language=stt_language, # Use the language from metadata
            model=stt_model, # Use the model from metadata
            api_key="sk_ulxiujru_u6mJruLSnrxDSyuili7ZkpHI",
        )
        logger.info("Successfully initialized Sarvam STT provider")
    elif stt_provider == "assemblyai":
        logger.info("AssemblyAI STT provider detected - initializing AssemblyAI STT")
        # AssemblyAI STT initialization
        # Reference: https://www.assemblyai.com/docs/api-reference/streaming-api/streaming-api
        # The AssemblyAI Streaming API supports speech_model parameter:
        # - universal-streaming-english (default)
        # - universal-streaming-multilingual
        # The language parameter is passed to stream() method, not STT() constructor
        # When a non-English language is passed to stream(), the plugin should automatically
        # use universal-streaming-multilingual model, or it can be explicitly configured
        # via the speech_model query parameter in the WebSocket connection
        stt_instance = assemblyai.STT(
            api_key="1d42ae099f7b4f78bf6705e4fa5a9f4f",
        )
        # Determine if we should use multilingual model (when language is not English)
        use_multilingual = assemblyai_language != "en" if assemblyai_language else True
        model_name = "universal-streaming-multilingual" if use_multilingual else "universal-streaming-english"
        logger.info(f"Successfully initialized AssemblyAI STT provider (language: {assemblyai_language}, will use {model_name} model)")
    elif stt_provider == "soniox":
        logger.info("Soniox STT provider detected - initializing Soniox STT")
        # Soniox STT initialization
        # Reference: https://soniox.com/docs/stt/integrations/livekit
        # Soniox uses STTOptions for configuration, passed via params parameter
        # Language hints help the model prioritize specific languages and improve accuracy
        # Use language_hints from metadata if provided, otherwise construct from language
        if soniox_language_hints is not None:
            # Ensure language_hints is a list of individual language codes
            if isinstance(soniox_language_hints, list):
                # Flatten any nested lists and parse comma-separated strings
                language_hints = []
                for item in soniox_language_hints:
                    if isinstance(item, str):
                        if "," in item:
                            # Parse comma-separated string
                            languages = [lang.strip().lower() for lang in item.split(",") if lang.strip()]
                            language_hints.extend(languages)
                        else:
                            language_hints.append(item.strip().lower() if item.strip() else item)
                    else:
                        language_hints.append(item)
                # Remove duplicates while preserving order
                seen = set()
                unique_hints = []
                for lang in language_hints:
                    if lang and lang not in seen:
                        seen.add(lang)
                        unique_hints.append(lang)
                language_hints = unique_hints
            elif isinstance(soniox_language_hints, str):
                # Parse comma-separated string
                language_hints = [lang.strip().lower() for lang in soniox_language_hints.split(",") if lang.strip()]
            else:
                language_hints = [str(soniox_language_hints)]
        elif soniox_language == "en":
            language_hints = ["en"]
        else:
            # For non-English languages, include both the target language and English for code-switching
            language_hints = [soniox_language, "en"]
        
        # Ensure language_hints is a list of strings (not empty)
        if not language_hints or not all(isinstance(lang, str) for lang in language_hints):
            logger.warning(f"Invalid language_hints format: {language_hints}, defaulting to ['en']")
            language_hints = ["en"]
        
        # Create STTOptions with model and language hints
        soniox_options = soniox.STTOptions(
            model=soniox_model,  # Use the model from metadata (default: stt-rt-v3)
            language_hints=language_hints,
        )
        
        stt_instance = soniox.STT(
            api_key="174cd78779a6af451ab0d4bff817583b6a8115e6e360cb98a6cf61e1780e8187",
            params=soniox_options,  # Pass options via params parameter
        )
        logger.info(f"Successfully initialized Soniox STT provider with model={soniox_model}, language={soniox_language}, language_hints={language_hints}")
    else:
        # Invalid or unsupported STT provider, fallback to Deepgram
        logger.warning(f"Unsupported STT provider '{stt_provider}' (type: {type(stt_provider)}, repr: {repr(stt_provider)}), falling back to Deepgram STT")
        stt_instance = deepgram.STT(
            model="nova-2",
            language=deepgram_language, # Use the language from metadata
            keywords=boost_keywords,
            api_key="f7a9b9b316e2ec5826f8ffc063d097013ee5de84",
        )
        logger.info("Using Deepgram STT provider (fallback)")

    # Configure LLM based on metadata
    # Default: Azure OpenAI (backwards compatible)
    selected_llm = None

    normalized_llm_provider = (llm_provider or "").strip().lower() if llm_provider is not None else ""
    logger.info(f"llm_provider from metadata: {repr(llm_provider)} (normalized: {normalized_llm_provider})")
    logger.info(f"llm_model from metadata: {repr(llm_model)}")

    # If llm_provider is not provided or empty, use Azure OpenAI as before
    if not normalized_llm_provider or normalized_llm_provider in {"", "azure", "azure_openai", "openai"}:
        # If a custom deployment name is provided via llm_model, use it; otherwise default
        azure_deployment = llm_model or "gpt-4o-mini"
        selected_llm = openai.LLM.with_azure(
            azure_deployment=azure_deployment,
        )
        logger.info(f"Using Azure OpenAI LLM with deployment={azure_deployment}")
    elif normalized_llm_provider in {"google", "gemini"}:
        # Google Gemini via LiveKit plugin
        # If llm_model not provided, default to a sensible Gemini model
        gemini_model = llm_model or "gemini-2.5-flash-lite"
        selected_llm = google.LLM(
            model=gemini_model,
            api_key="AIzaSyAIzskw0budH0cZ3SXzXhjp2Z1xUlV9vCk",  # <-- hardcoded key
        )
        logger.info(f"Using Google Gemini LLM with model={gemini_model}")
    else:
        # Unknown provider; fall back to Azure OpenAI for safety
        fallback_deployment = llm_model or "gpt-4o-mini"
        selected_llm = openai.LLM.with_azure(
            azure_deployment=fallback_deployment,
        )
        logger.warning(
            f"Unsupported llm_provider '{llm_provider}', falling back to Azure OpenAI with deployment={fallback_deployment}"
        )

    # Configure AgentSession with smart_interruptions if enabled
    session_kwargs = {
        "stt": stt_instance,
        "llm": selected_llm,
        "tts": tts_config,
    }
    
    # Configure VAD to be less aggressive - require longer silence before considering speech ended
    # This prevents interrupting users mid-speech when they pause briefly
    # Increased min_speech_duration to filter out brief acknowledgment sounds (hmm, uh, okay)
    session_kwargs["vad"] = silero.VAD.load(
        min_speech_duration=0.8,  # Increased from 0.5 to 0.8 - filters out brief acknowledgments like "hmm", "uh", "okay"
        min_silence_duration=1.5,  # Increased from 0.55 to 1.5 seconds - requires longer silence before ending turn
        prefix_padding_duration=0.5,  # Padding before speech
        max_buffered_speech=60.0,  # Maximum buffered speech duration
        activation_threshold=0.6,  # Increased from 0.5 to 0.6 - less sensitive to brief sounds
        sample_rate=16000,  # Sample rate
        force_cpu=True,  # Use CPU for VAD
    )
    
    # Allow the LLM to generate a response while waiting for the end of turn
    # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
    session_kwargs["preemptive_generation"] = True
    
    # Add interrupt_min_words=2 if smart_interruptions=yes
    if smart_interruptions.lower() == "yes":
        session_kwargs["min_interruption_words"] = 2
        # Disable interruptions when smart_interruptions is enabled
        session_kwargs["allow_interruptions"] = False
        logger.info("Smart interruptions enabled with min_interruption_words=2, min_silence_duration=1.5s, and interruptions disabled")
    else:
        session_kwargs["allow_interruptions"] = True
        # Require at least 2 words for interruption to filter out brief acknowledgments (hmm, uh, okay, etc.)
        session_kwargs["min_interruption_words"] = 2
        logger.info("Normal interruptions enabled with min_interruption_words=2 to filter brief acknowledgments, VAD min_silence_duration=1.5s")

    # Add turn detection parameters (only apply when smart_interruptions is not "yes")
    if smart_interruptions.lower() != "yes":
        # Increased from 0.5 to 1.2 seconds - requires longer interruption duration to filter out brief acknowledgments
        session_kwargs["min_interruption_duration"] = 1.2
        session_kwargs["min_endpointing_delay"] = 0.8  # Increased from 0.5 to 0.8 seconds - wait longer before endpointing
        session_kwargs["max_endpointing_delay"] = 6.0  # Default: 6.0 seconds
    
    # Add user_away_timeout for idle user detection
    session_kwargs["user_away_timeout"] = 12.5
    
    logger.info(f"Turn detection parameters: allow_interruptions={session_kwargs['allow_interruptions']}")
    if smart_interruptions.lower() != "yes":
        logger.info(f"Additional turn detection parameters: min_interruption_duration={session_kwargs.get('min_interruption_duration')}, min_endpointing_delay={session_kwargs.get('min_endpointing_delay')}, max_endpointing_delay={session_kwargs.get('max_endpointing_delay')}")

    session = AgentSession(**session_kwargs)

    # Idle user detection: ping user 3 times if they're away, then close the session
    user_presence_inactivity_task: asyncio.Task | None = None

    async def user_presence_task():
        # try to ping the user 3 times, if we get no answer, close the session
        for _ in range(3):
            await session.generate_reply(
                instructions=(
                    "The user has been inactive. Politely check if the user is still present."
                )
            )
            await asyncio.sleep(10)
        session.shutdown()

    @session.on("user_state_changed")
    def _user_state_changed(ev: UserStateChangedEvent):
        nonlocal user_presence_inactivity_task
        if ev.new_state == "away":
            user_presence_inactivity_task = asyncio.create_task(user_presence_task())
            return
        # ev.new_state: listening, speaking, ..
        if user_presence_inactivity_task is not None:
            user_presence_inactivity_task.cancel()
            user_presence_inactivity_task = None

    # Force normalization on every TTS call, even when the framework calls session.say directly
    original_session_say = session.say
    async def normalized_session_say(text: str, **kwargs):
        try:
            normalized_text = assistant._normalize_tts_text(text)
        except Exception:
            normalized_text = text
        return await original_session_say(normalized_text, **kwargs)
    session.say = normalized_session_say

    # Also wrap underlying TTS synthesizer in case the framework bypasses session.say
    try:
        import inspect
        tts_engine = getattr(session, "tts", None)
        if tts_engine is not None:
            # Helper to handle both sync and async callables
            async def _maybe_await(result):
                try:
                    if inspect.isawaitable(result):
                        return await result
                except Exception:
                    # Fallback: just return as-is if inspect fails
                    return result
                return result

            # Wrap speak(text, ...)
            if hasattr(tts_engine, "speak") and callable(tts_engine.speak):
                _orig_speak = tts_engine.speak
                async def _norm_speak(text: str, *args, **kwargs):
                    try:
                        text = assistant._normalize_tts_text(text)
                    except Exception:
                        pass
                    return await _maybe_await(_orig_speak(text, *args, **kwargs))
                tts_engine.speak = _norm_speak

            # Note: We don't wrap synthesize() as it's used as an async context manager
            # and text normalization already happens at higher levels (assistant.say, session.say, llm_node)
    except Exception as _e:
        logger.warning(f"Could not wrap TTS engine for normalization: {_e}")

    # Track conversation items with timing information
    global conversation_items_with_timing
    conversation_items_with_timing = []
    session_start_time = time.time()
    last_activity_time = session_start_time
    inactivity_task: asyncio.Task | None = None
    auto_end_task: asyncio.Task | None = None
    
    # Initialize participant identity as unknown for now
    global global_participant_identity
    global_participant_identity = "unknown"
    
    # Flag to track if first transcript has been processed
    first_transcript_processed = False
    transcript_count = 0

    # Inactivity monitoring fully removed

    # Helper to mark activity
    def _mark_activity():
        nonlocal last_activity_time
        last_activity_time = time.time()

    # Inactivity watchdog: hang up if no activity for 80 seconds
    async def _inactivity_watchdog():
        try:
            while True:
                await asyncio.sleep(5)
                no_activity_for = time.time() - last_activity_time
                if no_activity_for >= 80:
                    logger.info("No activity detected for 80 seconds. Ending call.")
                    # Stop all recordings if audio recorder is available
                    if global_audio_recorder is not None:
                        for identifier in list(global_audio_recorder.tracks.keys()):
                            global_audio_recorder.stop_recording(identifier)
                        await asyncio.sleep(2)
                        try:
                            global_audio_recorder.cleanup()
                        except Exception as e:
                            logger.error(f"Error during audio recorder cleanup for inactivity watchdog: {str(e)}")
                    await hangup_call()
                    break
        except Exception as e:
            logger.error(f"Error in inactivity watchdog: {str(e)}")
    
    # Auto-end call watchdog: hang up after specified minutes
    async def _auto_end_call_watchdog():
        try:
            call_end_seconds = call_end_auto_minutes * 60  # Convert minutes to seconds
            logger.info(f"Auto-end call watchdog started. Call will end automatically after {call_end_auto_minutes} minutes ({call_end_seconds} seconds)")
            
            # Wait for the specified duration
            await asyncio.sleep(call_end_seconds)
            
            logger.info(f"Auto-end call timer expired ({call_end_auto_minutes} minutes). Ending call automatically.")
            
            # Check if call is already ending
            global global_call_ending
            if global_call_ending:
                logger.info("Call end already in progress, skipping auto-end")
                return
            
            global_call_ending = True
            
            # Stop all recordings if audio recorder is available
            if global_audio_recorder is not None:
                for identifier in list(global_audio_recorder.tracks.keys()):
                    global_audio_recorder.stop_recording(identifier)
                await asyncio.sleep(2)
                try:
                    global_audio_recorder.cleanup()
                    logger.info("Audio recorder cleanup completed for auto-end call watchdog")
                except Exception as e:
                    logger.error(f"Error during audio recorder cleanup for auto-end call watchdog: {str(e)}")
            
            # End the call
            await hangup_call()
        except asyncio.CancelledError:
            logger.info("Auto-end call watchdog cancelled")
        except Exception as e:
            logger.error(f"Error in auto-end call watchdog: {str(e)}")

    # Event listener for conversation items
    def on_conversation_item_added(event):
        nonlocal first_transcript_processed, transcript_count
        _mark_activity()
        
        current_time = time.time()
        elapsed_seconds = current_time - session_start_time
        
        # Subtract 5 seconds to account for recording delay
        adjusted_elapsed_seconds = max(0, elapsed_seconds - 5)
        
        # Convert seconds to MM:SS format
        minutes = int(adjusted_elapsed_seconds // 60)
        seconds = int(adjusted_elapsed_seconds % 60)
        timestamp = f"{minutes:02d}:{seconds:02d}"
        
        # Extract the conversation item from the event
        item = event.item
        
        # Try to get text from different possible attributes
        item_text = ""
        speaker = "unknown"
        
        # Check for text in different possible locations
        if hasattr(item, 'text') and item.text:
            item_text = item.text
        elif hasattr(item, 'content') and item.content:
            item_text = item.content
        elif hasattr(item, 'message') and item.message:
            item_text = item.message
        elif hasattr(item, 'transcript') and item.transcript:
            item_text = item.transcript
        
        # Determine speaker
        if hasattr(item, 'speaker'):
            speaker = item.speaker
        elif hasattr(item, 'role'):
            speaker = item.role
        elif hasattr(item, 'participant'):
            speaker = item.participant
        
        # If still no text, try to get it from the item's dict representation
        if not item_text and hasattr(item, '__dict__'):
            item_dict = item.__dict__
            for key in ['text', 'content', 'message', 'transcript']:
                if key in item_dict and item_dict[key]:
                    item_text = item_dict[key]
                    break
        
        # Handle text that might be a list
        if isinstance(item_text, list):
            item_text = ' '.join(item_text)
        elif not isinstance(item_text, str):
            item_text = str(item_text) if item_text else ""
        
        # Clean up the text
        item_text = item_text.strip()

        # Normalize agent-authored text so transcripts/logs reflect replacements too
        try:
            if isinstance(speaker, str) and speaker.lower() == "agent" and item_text:
                item_text = assistant._normalize_tts_text(item_text)
        except Exception as e:
            logger.warning(f"Agent text normalization skipped due to error: {e}")
        
        # Convert assistant to agent
        if speaker.lower() == "assistant":
            speaker = "agent"
        
        # Append slimmed item to avoid retaining large SDK objects; bound the list to prevent leaks
        conversation_items_with_timing.append({
            "timestamp": timestamp,
            "elapsed_seconds": adjusted_elapsed_seconds,
            "text": item_text,
            "speaker": speaker
        })
        if len(conversation_items_with_timing) > 5000:
            try:
                conversation_items_with_timing.pop(0)
            except Exception:
                pass
        
        logger.info(f"Conversation item added at {timestamp}: {item_text} (Speaker: {speaker})")
        
        # Increment transcript counter for participant
        global participant_transcript_count
        if speaker == global_participant_identity and item_text.strip():
            participant_transcript_count[global_participant_identity] = participant_transcript_count.get(global_participant_identity, 0) + 1
            logger.info(f"Transcript count: {participant_transcript_count[global_participant_identity]}")

    # Register the event listener
    session.on("conversation_item_added", on_conversation_item_added)

    # Add event handler to monitor LLM responses for call ending
    @session.on("agent_speech_committed")
    def on_agent_speech_committed(msg):
        """Monitor agent responses for call ending indicators."""
        try:
            # Don't end call if API call is in progress
            global global_api_call_in_progress
            if global_api_call_in_progress:
                logger.info("Skipping call end check - API call in progress")
                return
            
            content = msg.content.lower()
            
            # Check for call ending indicators in agent's response
            # Exclude phrases that might appear during API calls
            call_ending_indicators = [
                "goodbye", "bye", "thank you", "have a great day", 
                "take care", "see you later", "call ended", "ending call",
                "conversation complete", "call complete"
            ]
            
            # Don't trigger if the message contains API-related phrases
            api_related_phrases = ["check", "checking", "let me", "just a moment", "please wait", "fetching", "retrieving"]
            if any(phrase in content for phrase in api_related_phrases):
                logger.info("Skipping call end - message contains API-related phrases")
                return
            
            for indicator in call_ending_indicators:
                if indicator in content:
                    logger.info(f"Agent response contains call ending indicator: '{indicator}'")
                    # Trigger call ending after a short delay to allow the message to be spoken
                    asyncio.create_task(delayed_call_end())
                    return
                    
        except Exception as e:
            logger.error(f"Error in agent speech committed handler: {str(e)}")
    
    # Add event handler to intercept agent speech before it's spoken
    @session.on("agent_speech_started")
    def on_agent_speech_started(msg):
        """Intercept agent speech and log the content for debugging."""
        try:
            _mark_activity()
            if hasattr(msg, 'content') and msg.content:
                logger.info(f"Agent speech started with content: '{msg.content}'")
        except Exception as e:
            logger.error(f"Error in agent speech started handler: {str(e)}")

    async def delayed_call_end():
        """End the call after a short delay to allow the final message to be spoken."""
        await asyncio.sleep(3)  # Wait 3 seconds for the message to be spoken
        
        try:
            global global_call_ending, global_api_call_in_progress
            if global_call_ending:
                return
            
            # Don't end call if API call is in progress
            if global_api_call_in_progress:
                logger.info("Delaying call end - API call still in progress")
                # Wait a bit more and check again
                await asyncio.sleep(5)
                if global_api_call_in_progress:
                    logger.info("Cancelling call end - API call still in progress after delay")
                    return
            
            global_call_ending = True
            logger.info(f"LLM decided to end call for participant: {global_participant_identity}")
            
            # Generate a friendly closing message before ending the call
            try:
                await session.generate_reply(
                    instructions="Close the call by saying thank you, bye",
                )
                logger.info("Generated friendly closing message before ending call")
            except Exception as e:
                logger.error(f"Error generating closing message: {str(e)}")
            
            # Stop all recordings if audio recorder is available
            if global_audio_recorder is not None:
                for identifier in list(global_audio_recorder.tracks.keys()):
                    global_audio_recorder.stop_recording(identifier)
                
                # Wait for recordings to be processed
                await asyncio.sleep(2)
                
                # Perform cleanup
                try:
                    global_audio_recorder.cleanup()
                    logger.info("Audio recorder cleanup completed for LLM-initiated end_call")
                except Exception as e:
                    logger.error(f"Error during audio recorder cleanup for end_call: {str(e)}")
            else:
                logger.warning("Global audio recorder is None, skipping audio cleanup")
            
            # Use the proper hangup_call function
            await hangup_call()
            
        except Exception as e:
            logger.error(f"Error in delayed_call_end: {str(e)}")

    await ctx.connect()
    
    await session.start(
        room=ctx.room,
        agent=assistant,
        room_input_options=RoomInputOptions(
            # LiveKit Cloud enhanced noise cancellation
            # - If self-hosting, omit this parameter
            # - For telephony applications, use `BVCTelephony` for best results
            noise_cancellation=noise_cancellation.BVC(), 
        ),
    )
    # Start inactivity watchdog
    inactivity_task = asyncio.create_task(_inactivity_watchdog())
    
    # Start auto-end call watchdog
    auto_end_task = asyncio.create_task(_auto_end_call_watchdog())

    # Get participant identity after room is connected
    try:
        participant = await ctx.wait_for_participant()
        global_participant_identity = participant.identity if participant and hasattr(participant, 'identity') else "unknown"
        logger.info(f"Using participant identity: {global_participant_identity}")
        
        # Update API tools context with participant identity
        api_tools_context["participant_identity"] = global_participant_identity
        logger.info(f"Updated API tools context with participant identity: {global_participant_identity}")
        
        # Note: Database updates are now moved to on_conversation_item_added function
        # and will only happen when the first transcript is added
        
    except Exception as e:
        logger.warning(f"Could not get participant identity: {e}, using 'unknown'")
        global_participant_identity = "unknown"
        api_tools_context["participant_identity"] = "unknown"

    # Add track event handlers for recording
    @ctx.room.on("track_subscribed")
    def on_track_subscribed(
        track: rtc.Track,
        publication: rtc.TrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            # Skip recording if it's a background audio track
            if publication.name == "background_audio":
                logger.info("Skipping recording for background audio track")
                return
                
            participant_identity = participant.identity
            # Check if this is the agent (session participant) or remote participant
            is_agent = participant_identity == session.participant.identity if hasattr(session, 'participant') else False
            
            if is_agent:
                logger.info(f"Agent audio track subscribed: {participant_identity}")
                global_audio_recorder.start_recording(track, participant_identity, is_agent=True)
            else:
                logger.info(f"Participant audio track subscribed: {participant_identity}")
                global_audio_recorder.start_recording(track, participant_identity)

    @ctx.room.on("local_track_published")
    def on_local_track_published(
        publication: rtc.TrackPublication,
    ):
        if publication.kind == rtc.TrackKind.KIND_AUDIO:
            # Skip recording if it's a background audio track
            if publication.name == "background_audio":
                logger.info("Skipping recording for background audio track")
                return
                
            track = publication.track
            if track:
                # Local tracks are typically agent tracks
                participant_identity = publication.participant.identity if hasattr(publication, 'participant') else "agent"
                if participant_identity == "unknown":
                    participant_identity = "agent"
                logger.info("Agent audio track published")
                global_audio_recorder.start_recording(track, participant_identity, is_agent=True)
            else:
                logger.warning("Track published but track object is None")

    @ctx.room.on("track_unsubscribed")
    def on_track_unsubscribed(
        track: rtc.Track,
        publication: rtc.TrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        global_audio_recorder.stop_recording(participant.identity)

    @ctx.room.on("local_track_unpublished")
    def on_local_track_unpublished(
        publication: rtc.TrackPublication,
    ):
        logger.info(f"Track unpublished for {publication.participant.identity}, recording will continue.")

    # Add room disconnect handler for cleanup
    @ctx.room.on("room_disconnected")
    def on_room_disconnected():
        logger.info("Room disconnected, cleaning up recordings")
        try:
            # Cancel inactivity watchdog if running
            nonlocal inactivity_task, auto_end_task
            if inactivity_task is not None:
                inactivity_task.cancel()
                inactivity_task = None
            if auto_end_task is not None:
                auto_end_task.cancel()
                auto_end_task = None
            # Stop all recordings
            for identifier in list(global_audio_recorder.tracks.keys()):
                global_audio_recorder.stop_recording(identifier)
            
            # Wait a bit for recordings to be processed
            asyncio.create_task(asyncio.sleep(2))
            
            # Cleanup will be handled by the shutdown callback
            # Ensure background audio is stopped to release resources
            try:
                asyncio.create_task(background_audio.stop())
            except Exception:
                pass
        except Exception as e:
            logger.error(f"Error during room disconnect cleanup: {str(e)}")

    # Add shutdown callback to save transcript to S3 and cleanup recordings
    async def write_transcript_to_s3():
        try:
            current_date = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"transcript_{global_participant_identity}_{current_date}.json"
            
            # Reuse S3 client (singleton)
            s3_client = get_s3_client()
            
            # Create enhanced transcript with timing information
            enhanced_transcript = {
                "room_name": ctx.room.name,
                "participant_identity": global_participant_identity,
                "session_start_time": datetime.fromtimestamp(session_start_time).isoformat(),
                "session_duration_seconds": time.time() - session_start_time,
                "conversation_items": []
            }
            
            # Process conversation items with timing
            for i, item_data in enumerate(conversation_items_with_timing):
                start_time = item_data["timestamp"]
                start_seconds = item_data["elapsed_seconds"]
                text = item_data["text"]
                speaker = item_data["speaker"]
                
                # Calculate end time (estimate based on next item or current time)
                if i + 1 < len(conversation_items_with_timing):
                    end_seconds = conversation_items_with_timing[i + 1]["elapsed_seconds"]
                    end_time = conversation_items_with_timing[i + 1]["timestamp"]
                else:
                    # Use adjusted end time (subtract 5 seconds from current time)
                    end_seconds = max(0, (time.time() - session_start_time) - 5)
                    minutes = int(end_seconds // 60)
                    seconds = int(end_seconds % 60)
                    end_time = f"{minutes:02d}:{seconds:02d}"
                
                # Format time range for display
                if end_seconds < 60:
                    time_range = f"[{int(start_seconds)} - {int(end_seconds)}]"
                else:
                    start_min = int(start_seconds // 60)
                    start_sec = int(start_seconds % 60)
                    end_min = int(end_seconds // 60)
                    end_sec = int(end_seconds % 60)
                    time_range = f"[{start_min}:{start_sec:02d} - {end_min}:{end_sec:02d}]"
                
                enhanced_item = {
                    "time_range": time_range,
                    "start_time": start_time,
                    "end_time": end_time,
                    "start_seconds": start_seconds,
                    "end_seconds": end_seconds,
                    "duration_seconds": end_seconds - start_seconds,
                    "speaker": speaker,
                    "text": text,
                    "formatted_line": f"{time_range} {speaker.capitalize()}: {text}"
                }
                
                enhanced_transcript["conversation_items"].append(enhanced_item)
            
            # Create the formatted transcript text
            session_start_datetime = datetime.fromtimestamp(session_start_time)
            session_end_datetime = datetime.now()
            
            formatted_transcript = f"""Conversation Transcript (Completed)
Participant: {global_participant_identity}
Start Time: {session_start_datetime.strftime('%Y-%m-%d %H:%M:%S')}
End Time: {session_end_datetime.strftime('%Y-%m-%d %H:%M:%S')}
Duration: {enhanced_transcript['session_duration_seconds']:.1f} seconds
--------------------------------------------------

"""
            
            for item in enhanced_transcript["conversation_items"]:
                if item["text"]:  # Only include items with actual text
                    formatted_transcript += f"{item['formatted_line']}\n"
            
            # Upload TXT file to S3
            bucket_name = "tabblyrecordings"
            current_date = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Reuse S3 client (singleton)
            s3_client = get_s3_client()
            
            # Upload TXT file
            txt_filename = f"transcript-doc-{global_participant_identity}.txt"
            txt_s3_key = f"transcripts/{txt_filename}"
            
            s3_client.put_object(
                Bucket=bucket_name,
                Key=txt_s3_key,
                Body=formatted_transcript,
                ContentType="text/plain"
            )
            
            logger.info(f"Transcript for {global_participant_identity} saved to s3://{bucket_name}/{txt_s3_key}")
            
            # --- SQL update based on transcript rows in JSON ---
            transcript_lines = [item for item in enhanced_transcript["conversation_items"] if item["text"]]
            transcript_count = len(transcript_lines)
            logger.info(f"[DB DEBUG] Transcript lines in JSON: {transcript_count}")
            if transcript_count >= 2:
                call_status = "Call Answered"
            else:
                call_status = "Not Answered"
            try:
                conn = mysql.connector.connect(**DB_CONFIG)
                cursor = conn.cursor()
                update_query = "UPDATE agent_call_logs SET call_ended = %s, call_status = %s WHERE participant_identity = %s"
                cursor.execute(update_query, ("yes", call_status, global_participant_identity))
                conn.commit()
                logger.info(f"[DB] Single update for participant_identity={global_participant_identity}: call_ended=yes, call_status={call_status}, transcript_count={transcript_count}")
            except Exception as e:
                logger.error(f"[DB] Error in single update: {str(e)}")
            finally:
                try:
                    cursor.close()
                    conn.close()
                except Exception as e:
                    logger.error(f"[DB] Error closing DB connection: {str(e)}")
            # --- END SQL update ---
            
            # Stop background audio to free buffers
            try:
                await background_audio.stop()
            except Exception:
                pass

            # Cleanup audio recordings
            try:
                global_audio_recorder.cleanup()
                logger.info("Audio recorder cleanup completed")
            except Exception as e:
                logger.error(f"Error during audio recorder cleanup: {str(e)}")
            
            # Delete the room when call is complete
            try:
                logger.info(f"Call completed. Deleting room: {ctx.room.name}")
                await ctx.api.room.delete_room(api.DeleteRoomRequest(room=ctx.room.name))
                logger.info(f"Room {ctx.room.name} deleted successfully.")
            except Exception as e:
                # If room already deleted (404/not_found), downgrade to info to avoid noisy logs
                msg = str(e).lower()
                if "not found" in msg or "does not exist" in msg:
                    logger.info(f"Room {ctx.room.name} already deleted (idempotent): {e}")
                else:
                    logger.error(f"Failed to delete room {ctx.room.name}: {e}")
            
        except Exception as e:
            logger.error(f"Failed to save transcript to S3: {e}")

    ctx.add_shutdown_callback(write_transcript_to_s3)

    # Only say the first line if it's not empty or blank
    if custom_first_line and custom_first_line.strip():
        # Normalize the first line text before speaking
        normalized_first_line = assistant._normalize_tts_text(custom_first_line)
        await session.say(
        normalized_first_line,
        allow_interruptions=False,
   )

    background_audio = BackgroundAudioPlayer(
        # play office ambience sound looping in the background
    ambient_sound=AudioConfig(BuiltinAudioClip.OFFICE_AMBIENCE, volume=0.8),
        # play keyboard typing sound when the agent is thinking
    thinking_sound=[
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.1),
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING2, volume=0.1),
    ],
    )

    await background_audio.start(room=ctx.room, agent_session=session)


# Health check HTTP server for DigitalOcean App Platform
class HealthCheckHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/health' or self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            response = json.dumps({
                'status': 'healthy', 
                'service': 'livekit-agent',
                'timestamp': datetime.now().isoformat()
            })
            self.wfile.write(response.encode())
        else:
            self.send_response(404)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'error': 'Not found'}).encode())
    
    def log_message(self, format, *args):
        # Suppress default logging to avoid noise
        pass

def start_health_check_server():
    """Start a simple HTTP health check server in a background thread."""
    try:
        port = int(os.getenv('PORT', '8081'))
        server = HTTPServer(('0.0.0.0', port), HealthCheckHandler)
        logger.info(f"Health check server started on port {port}")
        server.serve_forever()
    except Exception as e:
        logger.error(f"Failed to start health check server: {e}")
        # Don't exit - let the agent continue even if health check fails

if __name__ == "__main__":
    # Start health check server in background thread
    health_thread = threading.Thread(target=start_health_check_server, daemon=True)
    health_thread.start()
    
    # Give health check server a moment to start
    time.sleep(1)
    
    # Start LiveKit agent
    try:
        agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint, agent_name="central",))
    except Exception as e:
        logger.error(f"Failed to start LiveKit agent: {e}")
        raise
