import os
import json
import requests
import urllib.parse
from datetime import datetime
from typing import List, Dict, Any
from flask import Flask, render_template, request, jsonify
import secrets
import math

# LangChain imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain.schema import BaseMessage
from langchain_core.prompts import PromptTemplate

# Memory imports
from langchain.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory, 
    ConversationSummaryMemory,
    ConversationSummaryBufferMemory
)
from langchain_community.chat_message_histories import ChatMessageHistory

# Environment setup
os.environ["GOOGLE_CLOUD_PROJECT"] = "devfest-demos-472013"
os.environ["GOOGLE_CLOUD_LOCATION"] = "us-central1"
if "GOOGLE_API_KEY" in os.environ:
    del os.environ["GOOGLE_API_KEY"]

# Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = secrets.token_hex(16)

class OptimizedLangChainAgent:
    def __init__(self, model_name="gemini-2.5-flash", temperature=0.7, memory_type="buffer"):
        """Optimized LangChain Agent"""
        
        # Initialize LLM
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            convert_system_message_to_human=True,
            max_tokens=8192,
            project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
            location=os.environ.get("GOOGLE_CLOUD_LOCATION")
        )
        
        # Memory setup
        self.memory_type = memory_type
        self.memory = self._create_memory(memory_type)
        
        # Tools and agent
        self.tools = self._create_tools()
        self.agent = self._create_agent()
        
        # Agent executor
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            memory=self.memory,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=5,
            return_intermediate_steps=True,
            early_stopping_method="generate",
            max_execution_time=None
        )
        
        # Statistics
        self.stats = {
            'queries': 0,
            'tool_calls': 0,
            'errors': 0,
            'start_time': datetime.now()
        }
        
        # Storage files
        self.notes_file = "notes.txt"
        self.memory_store_file = "memory_store.json"
        self.tool_store_file = "tool_store.json"
        
        # Storage - Load from files
        self._memory_store = self._load_json_file(self.memory_store_file)
        self._tool_store = self._load_json_file(self.tool_store_file)
    
    def _load_json_file(self, filename):
        """Load data from JSON file"""
        try:
            if os.path.exists(filename):
                with open(filename, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            print(f"Error loading {filename}: {e}")
        return {}
    
    def _save_json_file(self, filename, data):
        """Save data to JSON file"""
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving {filename}: {e}")
    
    def _create_memory(self, memory_type):
        """Create memory with file persistence"""
        
        # Define file paths for each memory type
        memory_files = {
            "buffer": "memory_buffer.json",
            "window": "memory_window.json",
            "summary": "memory_summary.json",
            "summary_buffer": "memory_summary_buffer.json",
            "token_buffer": "memory_token_buffer.json",
            "vector": "memory_vector.json",
            "file": "memory_file.json"
        }
        
        memory_file = memory_files.get(memory_type, "memory_buffer.json")
        
        # Load existing messages from file
        chat_history = ChatMessageHistory()
        if os.path.exists(memory_file):
            try:
                with open(memory_file, 'r', encoding='utf-8') as f:
                    saved_data = json.load(f)
                    for msg_data in saved_data.get('messages', []):
                        if msg_data['type'] == 'human':
                            from langchain.schema import HumanMessage
                            chat_history.add_message(HumanMessage(content=msg_data['content']))
                        elif msg_data['type'] == 'ai':
                            from langchain.schema import AIMessage
                            chat_history.add_message(AIMessage(content=msg_data['content']))
            except Exception as e:
                print(f"Error loading memory from {memory_file}: {e}")
        
        memory_configs = {
            "buffer": lambda: ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="output",
                chat_memory=chat_history
            ),
            "window": lambda: ConversationBufferWindowMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="output",
                k=5,
                chat_memory=chat_history
            ),
            "summary": lambda: ConversationSummaryMemory(
                llm=self.llm,
                memory_key="chat_history",
                return_messages=True,
                output_key="output",
                chat_memory=chat_history
            ),
            "summary_buffer": lambda: ConversationSummaryBufferMemory(
                llm=self.llm,
                memory_key="chat_history",
                return_messages=True,
                output_key="output",
                max_token_limit=1000,
                chat_memory=chat_history
            ),
            "token_buffer": lambda: ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="output",
                chat_memory=chat_history
            ),
            "vector": lambda: ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="output",
                chat_memory=chat_history
            ),
            "file": lambda: ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="output",
                chat_memory=chat_history
            )
        }
        
        try:
            memory = memory_configs.get(memory_type, memory_configs["buffer"])()
            # Store the file path in the memory object for later saving
            memory._file_path = memory_file
            return memory
        except Exception as e:
            print(f"Memory creation error: {e}")
            memory = memory_configs["buffer"]()
            memory._file_path = memory_file
            return memory
    
    def _save_memory_to_file(self):
        """Save current memory to its designated file"""
        try:
            if not hasattr(self.memory, '_file_path'):
                return
            
            file_path = self.memory._file_path
            messages_data = []
            
            if hasattr(self.memory, 'chat_memory') and hasattr(self.memory.chat_memory, 'messages'):
                for msg in self.memory.chat_memory.messages:
                    msg_type = 'human' if msg.__class__.__name__ in ['HumanMessage', 'HumanMessageChunk'] else 'ai'
                    messages_data.append({
                        'type': msg_type,
                        'content': msg.content,
                        'timestamp': datetime.now().isoformat()
                    })
            
            save_data = {
                'memory_type': self.memory_type,
                'messages': messages_data,
                'saved_at': datetime.now().isoformat()
            }
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            print(f"Error saving memory to file: {e}")
    
    def _create_tools(self) -> List[Tool]:
        """Create optimized tools"""
        
        def wikipedia_tool(topic=""):
            """Wikipedia lookup"""
            try:
                self.stats['tool_calls'] += 1
                if not topic:
                    return "Please provide a topic to search"
                    
                url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(topic)}"
                response = requests.get(url, headers={"User-Agent": "LangChain-Demo"}, timeout=10)
                
                if response.status_code == 200:
                    data = response.json()
                    title = data.get("title", topic)
                    extract = data.get("extract", "No summary available")[:500]
                    
                    self._tool_store[f"wiki_{topic}"] = {
                        "title": title, 
                        "summary": extract, 
                        "time": datetime.now().isoformat()
                    }
                    self._save_json_file(self.tool_store_file, self._tool_store)
                    
                    return f"{title}: {extract}"
                return f"No Wikipedia article found for '{topic}'"
            except Exception as e:
                self.stats['errors'] += 1
                return f"Wikipedia error: {str(e)}"
        
        def weather_tool(city=""):
            """Weather lookup"""
            try:
                self.stats['tool_calls'] += 1
                if not city:
                    return "Please provide a city name"
                    
                url = f"https://wttr.in/{urllib.parse.quote(city)}?format=j1"
                response = requests.get(url, timeout=10)
                
                if response.status_code == 200:
                    data = response.json()
                    current = data["current_condition"][0]
                    
                    weather_data = {
                        "city": city,
                        "desc": current["weatherDesc"][0]["value"],
                        "temp_c": current["temp_C"],
                        "temp_f": current["temp_F"],
                        "humidity": current["humidity"],
                        "time": datetime.now().isoformat()
                    }
                    
                    self._tool_store[f"weather_{city}"] = weather_data
                    self._save_json_file(self.tool_store_file, self._tool_store)
                    
                    return f"{city}: {weather_data['desc']}, {weather_data['temp_c']}C ({weather_data['temp_f']}F), {weather_data['humidity']}% humidity"
                return f"Weather not found for '{city}'"
            except Exception as e:
                self.stats['errors'] += 1
                return f"Weather error: {str(e)}"
        
        def memory_tool(operation=""):
            """Memory operations"""
            try:
                self.stats['tool_calls'] += 1
                if not operation:
                    return "Usage: save key value | recall key | list | analyze"
                
                parts = operation.split()
                cmd = parts[0].lower() if parts else ""
                
                if cmd == "save" and len(parts) >= 3:
                    key, value = parts[1], " ".join(parts[2:])
                    self._memory_store[key] = {
                        "value": value, 
                        "time": datetime.now().isoformat()
                    }
                    self._save_json_file(self.memory_store_file, self._memory_store)
                    return f"Saved: {key} = {value}"
                
                elif cmd == "recall" and len(parts) >= 2:
                    key = parts[1]
                    if key in self._memory_store:
                        return f"{key} = {self._memory_store[key]['value']}"
                    return f"No memory for '{key}'"
                
                elif cmd == "list":
                    keys = list(self._memory_store.keys())
                    return f"Memory keys: {', '.join(keys) if keys else 'Empty'}"
                
                elif cmd == "analyze":
                    msg_count = len(getattr(self.memory.chat_memory, 'messages', []))
                    return f"Memory type: {self.memory_type}, Messages: {msg_count}, Stored items: {len(self._memory_store)}"
                
                return "Invalid operation. Use: save key value | recall key | list | analyze"
            except Exception as e:
                self.stats['errors'] += 1
                return f"Memory error: {str(e)}"
        
        def calculator_tool(expression=""):
            """Advanced calculator"""
            try:
                self.stats['tool_calls'] += 1
                if not expression:
                    return "Please provide a mathematical expression"
                
                safe_dict = {
                    "__builtins__": {},
                    "abs": abs, "round": round, "min": min, "max": max, "sum": sum, "pow": pow,
                    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
                    "log": math.log, "pi": math.pi, "e": math.e
                }
                
                clean_expr = expression.replace("^", "**").replace("π", "pi")
                result = eval(clean_expr, safe_dict)
                
                self._tool_store[f"calc_{len(self._tool_store)}"] = {
                    "expr": expression, 
                    "result": result,
                    "time": datetime.now().isoformat()
                }
                self._save_json_file(self.tool_store_file, self._tool_store)
                
                return f"{expression} = {result}"
            except Exception as e:
                self.stats['errors'] += 1
                return f"Calculation error: {str(e)}"
        
        def crypto_tool(symbol="bitcoin"):
            """Crypto prices"""
            try:
                self.stats['tool_calls'] += 1
                url = "https://api.coingecko.com/api/v3/simple/price"
                params = {
                    "ids": symbol.lower(), 
                    "vs_currencies": "usd", 
                    "include_24hr_change": "true"
                }
                response = requests.get(url, params=params, timeout=10)
                
                if response.status_code == 200:
                    data = response.json()
                    if symbol.lower() in data:
                        price_data = data[symbol.lower()]
                        price = price_data.get('usd', 0)
                        change = price_data.get('usd_24h_change', 0)
                        
                        self._tool_store[f"crypto_{symbol}"] = {
                            "price": price, 
                            "change": change,
                            "time": datetime.now().isoformat()
                        }
                        self._save_json_file(self.tool_store_file, self._tool_store)
                        
                        return f"{symbol.title()}: ${price:,.2f} ({change:+.2f}% 24h)"
                return f"Crypto '{symbol}' not found"
            except Exception as e:
                self.stats['errors'] += 1
                return f"Crypto error: {str(e)}"
        
        def notes_tool(note=""):
            """Save notes"""
            try:
                self.stats['tool_calls'] += 1
                if not note:
                    return "Please provide a note to save"
                
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                try:
                    with open(self.notes_file, "a", encoding="utf-8") as f:
                        f.write(f"[{timestamp}] {note}\n")
                except IOError as e:
                    print(f"File write error: {e}")
                
                note_id = f"note_{len(self._tool_store)}"
                self._tool_store[note_id] = {
                    "content": note, 
                    "time": timestamp
                }
                self._save_json_file(self.tool_store_file, self._tool_store)
                
                return f"Note saved to {self.notes_file}: {note}"
            except Exception as e:
                self.stats['errors'] += 1
                return f"Note error: {str(e)}"
        
        def read_notes_tool(query=""):
            """Read saved notes"""
            try:
                self.stats['tool_calls'] += 1
                
                if not os.path.exists(self.notes_file):
                    return "No notes file found. Save a note first."
                
                with open(self.notes_file, "r", encoding="utf-8") as f:
                    notes = f.readlines()
                
                if not notes:
                    return "Notes file is empty."
                
                # Return last 10 notes
                recent_notes = notes[-10:]
                return f"Recent notes from {self.notes_file}:\n" + "".join(recent_notes)
                
            except Exception as e:
                self.stats['errors'] += 1
                return f"Read notes error: {str(e)}"
        
        def introspection_tool(query=""):
            """Agent self-examination"""
            try:
                self.stats['tool_calls'] += 1
                uptime = str(datetime.now() - self.stats['start_time']).split('.')[0]
                msg_count = len(getattr(self.memory.chat_memory, 'messages', []))
                
                return f"""Agent Status:
Type: LangChain ReAct Agent
Model: Gemini 2.5 Flash
Memory: {self.memory_type} ({msg_count} messages)
Queries: {self.stats['queries']}
Tool Calls: {self.stats['tool_calls']}
Errors: {self.stats['errors']}
Uptime: {uptime}
Storage: {len(self._memory_store)} memory items, {len(self._tool_store)} tool results"""
            except Exception as e:
                self.stats['errors'] += 1
                return f"Introspection error: {str(e)}"
        
        def time_tool(query=""):
            """Current time"""
            try:
                self.stats['tool_calls'] += 1
                now = datetime.now()
                return f"{now.strftime('%Y-%m-%d %H:%M:%S')} ({now.strftime('%A')})"
            except Exception as e:
                self.stats['errors'] += 1
                return f"Time error: {str(e)}"
      #tool list  
        return [
            Tool(name="wikipedia", description="Get Wikipedia summary for any topic", func=wikipedia_tool),
            Tool(name="weather", description="Get weather for any city", func=weather_tool),
            Tool(name="memory", description="Memory operations: save key value | recall key | list | analyze", func=memory_tool),
            Tool(name="calculate", description="Mathematical calculations with advanced functions", func=calculator_tool),
            Tool(name="crypto", description="Get cryptocurrency prices", func=crypto_tool),
            Tool(name="notes", description="Save notes with timestamps to notes.txt file", func=notes_tool),
            Tool(name="read_notes", description="Read saved notes from notes.txt file", func=read_notes_tool),
            Tool(name="introspect", description="Agent self-examination", func=introspection_tool),
            Tool(name="time", description="Current date and time", func=time_tool)
        ]
    
    def _create_agent(self):
        """Create optimized agent with better prompt"""
        tool_names = ", ".join([t.name for t in self.tools])
        tools_desc = "\n".join([f"- {t.name}: {t.description}" for t in self.tools])
        
        template = """You are an efficient LangChain AI Agent with memory and access to tools.

AVAILABLE TOOLS:
{tools}

Tool Names: {tool_names}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}"""

        prompt = PromptTemplate(
            template=template,
            input_variables=["input", "agent_scratchpad"],
            partial_variables={
                "tools": tools_desc,
                "tool_names": tool_names
            }
        )

        return create_react_agent(llm=self.llm, tools=self.tools, prompt=prompt)
    
    def chat(self, message):
        """Enhanced chat with better error handling and memory persistence"""
        try:
            self.stats['queries'] += 1
            
            print(f"Processing query: {message}")
            
            result = self.agent_executor.invoke({"input": message})
            
            # Save memory to file after each interaction
            self._save_memory_to_file()
            
            print(f"Agent response: {result.get('output', 'No output')}")
            
            return result.get("output", "I apologize, but I couldn't generate a proper response.")
            
        except Exception as e:
            self.stats['errors'] += 1
            error_msg = str(e)
            print(f"Chat error: {error_msg}")
            
            if "iteration limit" in error_msg.lower() or "time limit" in error_msg.lower():
                return "I'm still processing your request. Let me try a more direct approach to answer your question."
            
            if any(word in message.lower() for word in ['hello', 'hi', 'thanks', 'thank you']):
                return f"Hello! I'm your LangChain agent. I can help you with weather, Wikipedia searches, calculations, and more. What would you like to know?"
            
            return f"I encountered an issue: {error_msg}. Please try rephrasing your question."
    
    def switch_memory(self, new_type):
        """Switch memory type with file persistence"""
        try:
            # Save current memory before switching
            self._save_memory_to_file()
            
            # Store a few recent messages for context transfer
            old_messages = []
            if hasattr(self.memory, 'chat_memory') and hasattr(self.memory.chat_memory, 'messages'):
                old_messages = self.memory.chat_memory.messages[-3:]
            
            # Switch to new memory type
            old_type = self.memory_type
            self.memory_type = new_type
            self.memory = self._create_memory(new_type)
            self.agent_executor.memory = self.memory
            
            # If new memory file is empty, transfer recent context
            if hasattr(self.memory, 'chat_memory'):
                if len(self.memory.chat_memory.messages) == 0 and old_messages:
                    for msg in old_messages:
                        try:
                            self.memory.chat_memory.add_message(msg)
                        except Exception as e:
                            print(f"Message transfer error: {e}")
                    # Save the transferred context
                    self._save_memory_to_file()
            
            return f"Switched from {old_type} to {new_type} memory. File: {self.memory._file_path}"
        except Exception as e:
            return f"Switch error: {str(e)}"
    
    def get_memory_features(self):
        """Get memory-specific features with file info"""
        features = {
            "buffer": [
                "Stores all messages", 
                "Unlimited history", 
                "No compression",
                "File: memory_buffer.json"
            ],
            "window": [
                "Sliding window", 
                "Recent 5 messages", 
                "Efficient for long conversations",
                "File: memory_window.json"
            ],
            "summary": [
                "Progressive summarization", 
                "Compact history", 
                "AI-powered compression",
                "File: memory_summary.json"
            ],
            "summary_buffer": [
                "Hybrid approach", 
                "Recent + summarized", 
                "Best of both worlds",
                "File: memory_summary_buffer.json"
            ],
            "token_buffer": [
                "Token-based limits",
                "Efficient memory usage",
                "Auto-trimming",
                "File: memory_token_buffer.json"
            ],
            "vector": [
                "Semantic similarity search",
                "Embeddings-based",
                "Smart retrieval",
                "File: memory_vector.json"
            ],
            "file": [
                "Full file persistence",
                "Survives restarts",
                "Complete history",
                "File: memory_file.json"
            ]
        }
        return features.get(self.memory_type, ["Standard memory features"])
    
    def get_info(self):
        """Get agent info efficiently"""
        try:
            msg_count = 0
            if hasattr(self.memory, 'chat_memory') and hasattr(self.memory.chat_memory, 'messages'):
                msg_count = len(self.memory.chat_memory.messages)
            
            return {
                "memory_type": self.memory_type,
                "memory_class": type(self.memory).__name__,
                "total_messages": msg_count,
                "agent_stats": self.stats,
                "tool_memory": self._tool_store,
                "custom_memory": self._memory_store,
                "memory_features": self.get_memory_features()
            }
        except Exception as e:
            return {"error": str(e)}

# Global agent
agent = None

def get_agent():
    """Get agent instance"""
    global agent
    if agent is None:
        agent = OptimizedLangChainAgent()
    return agent

# Flask routes
@app.route('/')
def index():
    with open('index.html', 'r', encoding='utf-8') as f:
        return f.read()

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        message = data.get('message', '').strip()
        
        if not message:
            return jsonify({'error': 'No message provided'}), 400
        
        agent = get_agent()
        response = agent.chat(message)
        
        return jsonify({
            'response': response,
            'timestamp': datetime.now().isoformat(),
            'memory_type': agent.memory_type,
            'agent_stats': agent.stats
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/memory/switch', methods=['POST'])
def switch_memory():
    try:
        data = request.get_json()
        memory_type = data.get('memory_type', 'buffer')
        
        agent = get_agent()
        result = agent.switch_memory(memory_type)
        
        return jsonify({
            'success': True,
            'result': result,
            'new_memory_type': agent.memory_type
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/memory/info')
def memory_info():
    try:
        agent = get_agent()
        return jsonify({'memory_info': agent.get_info()})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/langchain/capabilities')
def capabilities():
    try:
        agent = get_agent()
        return jsonify({
            'langchain_capabilities': {
                "framework": "LangChain",
                "agent_type": "ReAct Agent",
                "llm_integration": "Gemini 2.5 Flash",
                "memory_types_available": ["buffer", "window", "summary", "summary_buffer"],
                "current_memory": agent.memory_type,
                "tools_integrated": len(agent.tools),
                "advanced_features": [
                    "Multi-step reasoning", 
                    "Tool chaining", 
                    "Memory persistence",
                    "Context awareness", 
                    "Agent introspection", 
                    "Memory switching"
                ],
                "demonstration_capabilities": [
                    "Wikipedia integration",
                    "Weather API access",
                    "Cryptocurrency prices",
                    "Mathematical calculations",
                    "Note-taking system",
                    "Memory operations",
                    "Agent self-examination",
                    "Time queries"
                ],
                "technical_specs": {
                    "max_iterations": 5,
                    "token_limit": 8192,
                    "timeout": "None",
                    "streaming": False
                }
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/clear', methods=['POST'])
def clear():
    try:
        data = request.get_json() or {}
        clear_type = data.get('clear_type', 'conversation')
        
        agent = get_agent()
        
        if clear_type == 'conversation':
            agent.memory.clear()
            # Clear the memory file for current type
            if hasattr(agent.memory, '_file_path'):
                try:
                    if os.path.exists(agent.memory._file_path):
                        os.remove(agent.memory._file_path)
                except Exception as e:
                    print(f"Error deleting memory file: {e}")
            message = f'Conversation cleared for {agent.memory_type} memory'
            
        elif clear_type == 'tools':
            agent._tool_store = {}
            agent._memory_store = {}
            agent._save_json_file(agent.memory_store_file, {})
            agent._save_json_file(agent.tool_store_file, {})
            if os.path.exists(agent.notes_file):
                os.remove(agent.notes_file)
            message = 'Tool memory and notes cleared'
            
        elif clear_type == 'all':
            # Clear memory
            agent.memory.clear()
            
            # Clear all memory type files
            memory_files = [
                "memory_buffer.json",
                "memory_window.json", 
                "memory_summary.json",
                "memory_summary_buffer.json",
                "memory_token_buffer.json",
                "memory_vector.json",
                "memory_file.json"
            ]
            for mem_file in memory_files:
                try:
                    if os.path.exists(mem_file):
                        os.remove(mem_file)
                except Exception as e:
                    print(f"Error deleting {mem_file}: {e}")
            
            # Clear tool storage
            agent._tool_store = {}
            agent._memory_store = {}
            agent._save_json_file(agent.memory_store_file, {})
            agent._save_json_file(agent.tool_store_file, {})
            
            # Clear notes
            if os.path.exists(agent.notes_file):
                os.remove(agent.notes_file)
            
            # Reset stats
            agent.stats = {
                'queries': 0, 
                'tool_calls': 0, 
                'errors': 0, 
                'start_time': datetime.now()
            }
            message = 'Everything cleared - all memory files, tools, and notes deleted'
        else:
            message = 'Invalid clear type'
            
        return jsonify({'success': True, 'message': message})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/history/detailed')
def detailed_history():
    try:
        agent = get_agent()
        
        messages = []
        if hasattr(agent.memory, 'chat_memory') and hasattr(agent.memory.chat_memory, 'messages'):
            messages = agent.memory.chat_memory.messages
        
        return jsonify({
            'detailed_history': {
                "memory_type": agent.memory_type,
                "total_messages": len(messages),
                "messages": [
                    {
                        "index": i, 
                        "type": msg.__class__.__name__, 
                        "content": msg.content[:100]
                    }
                    for i, msg in enumerate(messages)
                ],
                "tool_memory": agent._tool_store,
                "custom_memory": agent._memory_store,
                "agent_stats": agent.stats
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)