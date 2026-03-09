# Privacy Policy

**RAG Builder Plugin**
Last updated: March 9, 2025

## Data Collection

This plugin does **not** collect, store, transmit, or process any personal data, usage data, telemetry, analytics, or any other information from users. It operates entirely within the user's local environment.

## What This Plugin Does

This plugin provides instructional guidance, code examples, Python scripts, and best practices for building Retrieval Augmented Generation (RAG) pipelines. The plugin skill file itself does not:

- Store any user information locally or remotely
- Track usage, behavior, or analytics
- Collect any form of personally identifiable information (PII)

## Third-Party API Usage

**Important:** Some bundled scripts call external APIs when run by the user:

- **`check-rag.py`** calls the **OpenAI API** for embeddings and LLM-based quality checks. Running this script transmits your query text and retrieved document chunks to OpenAI's servers.
- **`index-documents.py`** calls the **OpenAI Embeddings API** when run with `--embedding openai` (the default). Use `--embedding local` to keep all data local.
- **`benchmark-chunking.py`** uses **local sentence-transformers** only and does NOT call external APIs.

Users are responsible for:
- Reviewing OpenAI's privacy policy before sending sensitive data
- Managing their own API keys securely (via environment variables, never hardcoded)
- Choosing `--embedding local` when data must not leave the network

## Security

The bundled scripts process local files and interact with locally-configured vector stores. **`check-rag.py` and `index-documents.py` (with `--embedding openai`) transmit document content to OpenAI's API.** Use `--embedding local` or `benchmark-chunking.py` for fully offline operation.

## Disclaimer

THIS PLUGIN IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NONINFRINGEMENT.

THE AUTHOR(S) SHALL NOT BE HELD LIABLE FOR ANY CLAIM, DAMAGES, LOSSES, DATA LOSS, OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT, OR OTHERWISE, ARISING FROM, OUT OF, OR IN CONNECTION WITH THE USE OF THIS PLUGIN OR ANY CODE, SCRIPTS, OR RECOMMENDATIONS IT PROVIDES.

ALL GUIDANCE, CODE EXAMPLES, AND RECOMMENDATIONS ARE FOR EDUCATIONAL AND DEVELOPMENT PURPOSES ONLY. USERS ARE SOLELY RESPONSIBLE FOR REVIEWING, TESTING, AND VALIDATING ALL GENERATED CODE BEFORE DEPLOYING TO PRODUCTION ENVIRONMENTS.

**USE AT YOUR OWN RISK.**

## Changes to This Policy

Any updates to this privacy policy will be reflected in this file and the "Last updated" date above.

## Contact

For questions about this privacy policy, open an issue at: https://github.com/asim266/rag-builder/issues
