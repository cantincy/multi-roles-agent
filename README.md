# Multi-Roles Project

A Python-based web application for dynamic multi-role interactions, powered by LangGraph and FastAPI. Users can engage in conversations with different characters (e.g., "Yi Master" and "Ying").

## Overview

This project provides a web service via FastAPI, leveraging LangChain and LangGraph to enable dynamic multi-role conversations. Users can interact with distinct characters, each featuring unique personalities, speech styles, and behaviors.

## Features

- **Multi-Role Interaction**: Engage with different characters (e.g., "Yi Master" or "Ying") dynamically.
- **Role Customization**: Each character has a unique personality, language style, and behavior.
- **Memory Support**: Maintains conversation history for each role.
- **Web Service**: RESTful API built with FastAPI.
- **LangChain Integration**: Utilizes LangChain and LangGraph for conversation logic.

## Tech Stack

- **Python**: Core programming language.
- **FastAPI**: For building the web service.
- **LangChain**: For conversation management and role interactions.
- **LangGraph**: For constructing conversation flows.
- **Pydantic**: For data validation and model definitions.
- **Uvicorn**: ASGI server for running the FastAPI app.

## Installation & Setup

### Dependencies

Ensure Python 3.8+ is installed, then run:

```bash
pip install -r requirements.txt
```

### Running the Project
```bash
uvicorn main:app --reload
```
The service runs at http://127.0.0.1:8000 by default.