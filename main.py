import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from multi_roles_web.agent import Agent
from multi_roles_web.config import Config
from multi_roles_web.state import Role


class Query(BaseModel):
    query: str = ""
    role: str = ""


agent = Agent(memory_path=Config.MEMORY_PATH)
app = FastAPI()


@app.post("/invoke")
async def invoke(query: Query):
    if query.query == "" or query.role == "":
        return {
            "code": "1",
            "message": "error: query or role is empty"
        }

    if query.role != Role.Yi.value and query.role != Role.Ying.value:
        return {
            "code": "1",
            "message": "error: role is invalid"
        }

    try:
        print(f"query: {query.query}, role: {query.role}")
        response = agent.invoke(user_input=query.query, role=Role(query.role))
        print(f"response: {response}")
        return {
            "code": "0",
            "message": "success",
            "data": response
        }
    except Exception as e:
        return {
            "code": "1",
            "message": f"error: {str(e)}"
        }


def main():
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == '__main__':
    main()
