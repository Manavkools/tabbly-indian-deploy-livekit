from flask import Flask, jsonify, request
import agent.py  # Import your agent.py file to use its functions

app = Flask(__name__)  # Initialize the Flask app

# Route for triggering the AI agent
@app.route('/trigger', methods=['POST'])  # Define the POST endpoint
def trigger_agent():
    # Retrieve data from the incoming request
    data = request.json  # This assumes the incoming request is JSON

    # Call your agent logic with the data
    response = agent.run_agent(data)  # This runs the agent logic, passing the received data

    # Return the response as a JSON object
    return jsonify({'status': 'success', 'response': response})

# Start the Flask server
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)  # Make the API available on all network interfaces (0.0.0.0)
