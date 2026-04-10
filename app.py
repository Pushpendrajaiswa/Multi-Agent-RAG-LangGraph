import asyncio
from main_graph.graph_builder import graph

async def main():
    print("Enter your query (type -q to quit):")

    while True:
        query = input("> ").strip()

        if query == "-q":
            break

        if not query:
            continue

        result = await graph.ainvoke({"messages": query})

        response = result.get("messages", [])

        if response:
            print("\nResponse:\n", response[-1])


if __name__ == "__main__":
    asyncio.run(main())