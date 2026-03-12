#!/bin/bash
# Credit Card Fraud Detection System - Setup Script
# This script sets up the environment and runs basic tests

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║     Credit Card Fraud Detection System - Setup Script         ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored messages
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_info() {
    echo -e "ℹ $1"
}

# Check Python version
echo "1. Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.8"

if python3 -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)" 2>/dev/null; then
    print_success "Python $python_version detected (≥3.8 required)"
else
    print_error "Python 3.8 or higher is required. Current version: $python_version"
    exit 1
fi

# Check if pip is installed
echo ""
echo "2. Checking pip installation..."
if command -v pip3 &> /dev/null; then
    print_success "pip3 is installed"
else
    print_error "pip3 is not installed. Please install pip3 first."
    exit 1
fi

# Install dependencies
echo ""
echo "3. Installing dependencies..."
print_info "This may take a few minutes..."

if pip3 install -q -r requirements.txt; then
    print_success "All dependencies installed successfully"
else
    print_error "Failed to install dependencies"
    print_info "Try running manually: pip3 install -r requirements.txt"
    exit 1
fi

# Check for dataset
echo ""
echo "4. Checking for dataset..."
if [ -f "creditcard.csv" ]; then
    print_success "creditcard.csv found"
    
    # Check file size (should be around 150MB)
    file_size=$(du -m creditcard.csv | cut -f1)
    if [ "$file_size" -gt 100 ]; then
        print_success "Dataset file size looks correct (~${file_size}MB)"
    else
        print_warning "Dataset file seems too small (${file_size}MB). Please verify."
    fi
else
    print_warning "creditcard.csv not found"
    echo ""
    echo "Please download the dataset from:"
    echo "https://www.kaggle.com/mlg-ulb/creditcardfraud"
    echo ""
    echo "Place the 'creditcard.csv' file in the same directory as this script."
    echo ""
    read -p "Press Enter to continue with setup (dataset check will fail), or Ctrl+C to exit..."
fi

# Check disk space
echo ""
echo "5. Checking available disk space..."
available_space=$(df -m . | awk 'NR==2 {print $4}')
if [ "$available_space" -gt 1000 ]; then
    print_success "Sufficient disk space available (${available_space}MB)"
else
    print_warning "Low disk space (${available_space}MB). At least 1GB recommended."
fi

# Check memory
echo ""
echo "6. Checking system memory..."
if command -v free &> /dev/null; then
    total_mem=$(free -m | awk 'NR==2 {print $2}')
    if [ "$total_mem" -gt 6000 ]; then
        print_success "Sufficient RAM available (~${total_mem}MB)"
    else
        print_warning "System has ${total_mem}MB RAM. 8GB+ recommended for smooth execution."
    fi
else
    print_info "Unable to check memory (not a Linux system)"
fi

# Create outputs directory
echo ""
echo "7. Setting up directories..."
mkdir -p outputs
print_success "Created 'outputs' directory for results"

# Verify installation by importing modules
echo ""
echo "8. Verifying installation..."

python3 << EOF
import sys
try:
    import numpy
    import pandas
    import sklearn
    import xgboost
    import tensorflow
    import imblearn
    import matplotlib
    import seaborn
    print("✓ All required packages can be imported successfully")
    sys.exit(0)
except ImportError as e:
    print(f"✗ Import error: {e}")
    sys.exit(1)
EOF

if [ $? -eq 0 ]; then
    print_success "Package verification successful"
else
    print_error "Some packages failed to import"
    exit 1
fi

# Final summary
echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║                    Setup Complete!                             ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

if [ -f "creditcard.csv" ]; then
    echo "You're ready to run the fraud detection system!"
    echo ""
    echo "Quick start options:"
    echo "  1. Full pipeline:         python3 credit_card_fraud_detection.py"
    echo "  2. Interactive examples:  python3 quick_start_examples.py"
    echo "  3. Jupyter notebook:      jupyter notebook fraud_detection_notebook.ipynb"
    echo ""
    print_success "Setup successful - you can start immediately!"
else
    echo "Setup is complete, but you still need to:"
    echo "  1. Download creditcard.csv from Kaggle"
    echo "  2. Place it in the current directory"
    echo "  3. Run: python3 credit_card_fraud_detection.py"
    echo ""
    print_warning "Download the dataset before running the system"
fi

echo ""
echo "For help and documentation, see README.md or PROJECT_SUMMARY.txt"
echo ""
