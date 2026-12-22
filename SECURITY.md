# Security and privacy

ChatPDF is designed for local, single-user educational use, not untrusted public hosting.

- Store credentials in an ignored local `.env` file. Never commit a key or upload confidential documents.
- Questions and retrieved text are sent to the configured Groq service. Local embeddings do not mean end-to-end offline processing.
- Upload limits and collection separation reduce risks but are not a sandbox. PDFs can be malicious, and model output can be misleading.
- Clearing or replacing a document detaches and attempts to delete its index. In-memory collections may remain after a disconnected session until the process exits.
- If an API key has been committed, revoke and replace it with the provider; removal from the latest commit alone is insufficient.

## Reporting

For security-sensitive bugs, contact the repository maintainer privately through an available GitHub profile contact method. Do not post credentials, private PDF contents or exploit details in a public issue. If no private method is available, open a high-level issue requesting a private reporting channel without sensitive details.

Include affected version/commit, impact, and a minimal reproduction using synthetic data. A response time is not guaranteed.
