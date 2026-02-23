#!/bin/bash
# OptionsPro — EC2 Setup Script (Ubuntu 22.04 LTS)
# Usage: ssh ubuntu@<ip> 'bash -s' < deploy/setup.sh

set -euo pipefail

echo "=== OptionsPro EC2 Setup ==="

# System packages
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3.11 python3.11-venv python3-pip git

# Clone repo (skip if already exists)
if [ ! -d "/home/ubuntu/OptionsPro" ]; then
    echo "Clone the repo manually and copy .env before running this script"
    exit 1
fi

cd /home/ubuntu/OptionsPro

# Python environment
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Verify key imports
python -c "from main import LiveTradingBot; print('Import OK')"
python -c "from src.conviction.llm_scorer import ConvictionScorer; print('Conviction OK')"

# Install systemd service
sudo cp deploy/systemd/optionspro.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable optionspro

echo ""
echo "=== Setup Complete ==="
echo "Next steps:"
echo "  1. Edit .env with your API keys"
echo "  2. sudo systemctl start optionspro"
echo "  3. journalctl -u optionspro -f  (tail logs)"
echo ""
echo "Useful commands:"
echo "  sudo systemctl status optionspro"
echo "  sudo systemctl restart optionspro"
echo "  sudo systemctl stop optionspro"
