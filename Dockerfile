FROM python:3.11-slim

# Set the working directory
WORKDIR /app

# Install system dependencies if required by any of the python packages (e.g. chromadb sometimes requires build-essential for C++ extensions, though wheels are pre-built for most)
# RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Expose the default Streamlit port
EXPOSE 8501

# Run the Streamlit application
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
