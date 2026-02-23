#!/bin/bash
# OptionsPro Deployment Helper
#
# Usage:
#   ./scripts/deploy.sh docker    # Build and run Docker container
#   ./scripts/deploy.sh launchd   # Install macOS launchd service
#   ./scripts/deploy.sh stop      # Stop the bot
#   ./scripts/deploy.sh status    # Check bot status
#   ./scripts/deploy.sh logs      # Tail logs

set -e
cd "$(dirname "$0")/.."

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

case "${1}" in
    docker)
        echo -e "${GREEN}Building and starting Docker container...${NC}"
        docker compose -f deploy/docker-compose.yml up --build -d
        echo -e "${GREEN}Container started. Check logs:${NC}"
        echo "  docker compose -f deploy/docker-compose.yml logs -f"
        ;;

    launchd)
        echo -e "${GREEN}Installing launchd service...${NC}"
        mkdir -p logs
        cp deploy/launchd/com.optionspro.bot.plist ~/Library/LaunchAgents/
        launchctl load ~/Library/LaunchAgents/com.optionspro.bot.plist
        echo -e "${GREEN}Service installed. It will start at 9:00 AM on weekdays.${NC}"
        echo "  To start now: launchctl start com.optionspro.bot"
        echo "  To uninstall: launchctl unload ~/Library/LaunchAgents/com.optionspro.bot.plist"
        ;;

    stop)
        echo -e "${YELLOW}Stopping bot...${NC}"
        if docker compose -f deploy/docker-compose.yml ps --quiet 2>/dev/null | grep -q .; then
            docker compose -f deploy/docker-compose.yml down
            echo "Docker container stopped."
        fi
        if launchctl list | grep -q com.optionspro.bot 2>/dev/null; then
            launchctl stop com.optionspro.bot
            echo "Launchd service stopped."
        fi
        ;;

    status)
        echo -e "${GREEN}=== OptionsPro Status ===${NC}"
        # Docker
        if docker compose -f deploy/docker-compose.yml ps --quiet 2>/dev/null | grep -q .; then
            echo -e "Docker:  ${GREEN}RUNNING${NC}"
            docker compose -f deploy/docker-compose.yml ps
        else
            echo -e "Docker:  ${RED}NOT RUNNING${NC}"
        fi
        # Launchd
        if launchctl list 2>/dev/null | grep -q com.optionspro.bot; then
            echo -e "Launchd: ${GREEN}LOADED${NC}"
        else
            echo -e "Launchd: ${RED}NOT LOADED${NC}"
        fi
        # Heartbeat
        if [ -f data/state/heartbeat.json ]; then
            echo "Heartbeat:"
            cat data/state/heartbeat.json | python3 -m json.tool
        else
            echo -e "Heartbeat: ${RED}NO FILE${NC}"
        fi
        ;;

    logs)
        if [ -f logs/bot_stdout.log ]; then
            tail -f logs/bot_stdout.log
        elif docker compose -f deploy/docker-compose.yml ps --quiet 2>/dev/null | grep -q .; then
            docker compose -f deploy/docker-compose.yml logs -f
        else
            echo "No logs found. Bot may not be running."
        fi
        ;;

    *)
        echo "Usage: $0 {docker|launchd|stop|status|logs}"
        exit 1
        ;;
esac
