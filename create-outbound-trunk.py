import asyncio
import argparse
from livekit import api
from livekit.protocol.sip import CreateSIPOutboundTrunkRequest, SIPOutboundTrunkInfo

async def main():
    # Set up command-line argument parsing
    parser = argparse.ArgumentParser(description='Create SIP Outbound Trunk with dynamic phone numbers')
    parser.add_argument('--api_key', required=True, help='LiveKit API Key')
    parser.add_argument('--api_secret', required=True, help='LiveKit API Secret')
    parser.add_argument('--url', default='https://tabbly-m08l8mdk.livekit.cloud', help='LiveKit URL')
    parser.add_argument('--phone_numbers', required=True, help='Comma-separated list of phone numbers')

    args = parser.parse_args()

    # Initialize the LiveKitAPI with URL, API key, and secret
    livekit_api = api.LiveKitAPI(url=args.url, api_key=args.api_key, api_secret=args.api_secret)

    # Split phone numbers and clean up any extra spaces
    phone_numbers = [number.strip() for number in args.phone_numbers.split(',')]

    # Define the SIP trunk with dynamic phone numbers
    trunk = SIPOutboundTrunkInfo(
        name="Tabbly Outbound Trunk",
        address="tabbly.pstn.twilio.com",
        numbers=phone_numbers,
        auth_username="test",
        auth_password="Anushkamishra@2001"
    )

    request = CreateSIPOutboundTrunkRequest(
        trunk=trunk
    )

    # Create the SIP Outbound Trunk
    trunk = await livekit_api.sip.create_sip_outbound_trunk(request)

    print(f"Successfully created {trunk}")

    await livekit_api.aclose()

# Run the async function
asyncio.run(main())
