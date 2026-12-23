# ModelClinic

Audit a Python classification notebook and its actual train/test data. The app opens on a private account sign-in or signup screen. Every score, finding and chat response belongs to a user-selected audit.

## Run on Windows

1. Use **Extract All** and open the extracted ModelClinic folder. Use 64-bit Python 3.12 with the Windows Python launcher.
2. Double-click **Start-ModelClinic.bat**. The first setup installs dependencies over the internet. Keep the terminal open. Open the printed local address if the browser stays closed.
3. Create an account (name, email, password) or sign in. Use **Upload** to select your notebook and CSV. Check the column choices and select **Run audit**.
4. In **Ask ModelClinic**, choose **Offline**, **Ollama** or **Groq** in the sidebar. Use **Search cells** to inspect the evidence directly.

If the window closes, type `cmd` in the folder's address bar, press Enter and run `python launch.py`. Check `startup.log` for details. Run `python3 launch.py` on macOS or Linux with Python 3.12. Stop the server with Ctrl+C.

## Prepare your data

Provide a UTF-8 Python notebook (up to 10 MB) and a UTF-8 CSV (up to 15 MB). Feature and label column names are unrestricted; no example dataset or headers are required. Each row needs the input features, true class label and a column containing either `train` or `test` from the original experiment. Select these roles from your uploaded headers. Common names are suggested automatically; for unfamiliar names, choose the required fields yourself. A raw unsplit CSV does not establish the original train/test membership or model predictions. Include predicted class labels for every test row to score the model. Leave training predictions blank. Omit the prediction column entirely to audit code, overlap and the baseline alone.

For a pandas experiment, run this in your own notebook after making predictions. Use the feature frames from the actual split, in the same row order as the labels and predictions. Choose column names that do not overwrite input features.

```python
import pandas as pd

train_export = X_train.copy()
train_export["target"] = list(y_train)
train_export["partition"] = "train"
test_export = X_test.copy()
test_export["target"] = list(y_test)
test_export["partition"] = "test"
test_export["prediction"] = list(y_pred)
pd.concat([train_export, test_export], ignore_index=True).to_csv("audit.csv", index=False)
```

- The audit reads saved Python source without executing it. The AST rule follows direct assignments from `fit_transform` into a later imported `train_test_split` call in saved cell order. It reports skipped cells separately. Check execution order, aliases and helper functions manually.
- Overlap compares every remaining CSV field as text. Remove IDs and extra prediction columns. A match warrants checking whether the underlying records are the same.
- The baseline always predicts the most frequent training class. Scores use the held-out rows. Balanced accuracy averages recall over observed test classes. Up to 100 distinct test/predicted classes are supported. A dash denotes an undefined metric.

## Local AI settings and evidence

The repository includes quantized MiniLM and fine-tuned CodeBERT. Keep the full models folder when extracting a ZIP. The app decompresses the numbered XZ parts and checks the SHA-256 of each model on first use. A local training export in models/*.onnx takes precedence. Both run locally on CPU using ONNX Runtime. On each audit, the app indexes the saved code in chunks up to 12 lines or 360 characters. The encoders read up to 192 tokens per chunk. Each result carries its audit, cell and starting line. The five highest-ranked distinct cells are available per selected audit.

- **Offline** uses local retrieval and Python-generated explanations. Search supports FTS5 keywords, MiniLM cosine similarity, CodeBERT relevance for four audit topics, and a hybrid score. Scores rank candidates within a method. They are not evidence of a confirmed error.
- **Ollama** generates explanations on the local host. Install Ollama, start it, run `ollama pull qwen3:0.6b` or `ollama pull qwen3:4b`, then select that model in the sidebar.
- **Groq** uses `openai/gpt-oss-20b`. Enter a Groq API key in the password field or set `GROQ_API_KEY` before starting the local app. Use **Test Groq connection** to check the active key with a fixed greeting (no audit data). If your saved key is stale, select **Use a different API key**. Enable sharing in the sidebar to send audit evidence. Relevant source excerpts may contain sensitive information. Remove sensitive values from code before using hosted chat.
- Model-assisted answers use the current question, sometimes the previous question, retrieved code and selected report facts. Recognized questions route directly to Python tools. Other questions can use model-selected tools. Groq generates conversational answers, including preprocessing guidance, using the audit facts, relevant code and up to four recent turns from the same audit. The app retains a verified training-only preprocessing rule and checks cited cells and percentages; those checks reduce but cannot eliminate hallucinations. Code examples are illustrative and are not executed. If an answer fails a content check, ModelClinic requests one revision. Transport failures and HTTP errors go directly to the local audit. The source panel identifies the reason without recording credentials or discarded model output. When you request a preprocessing correction, the app can include a local numeric Python example even if the provider is unavailable. Check the example against your transformer and split settings before using it. Chat starts with plain-language guidance, explains technical terms and suggests practical fixes. Expand **Sources & technical details** to see the original audit facts, code excerpts and provider status. The new translucent glass theme is shared by the upload, report, history, search, comparison and chat screens.

## History and comparison

The local launcher binds to loopback. SQLite saves account profiles and salted password hashes in `~/.modelclinic/accounts.sqlite3`; each account receives a separate server-selected `users/<random-id>/history.sqlite3` for reports, filenames, notebook excerpts, search vectors, scores and conversations. Users cannot select a different account database from the interface. The raw CSV rows and API keys are not stored in the account database. Use Sign out on shared computers. The sign-in session expires when the Streamlit session ends; sign in again to retrieve your data.

Choose **Personalize assistant** to save explanation style and answer length per account. Clear a conversation or delete an audit from History to remove its associated conversation and evidence. Only the selected audit's recent conversation, preferences and evidence are provided to Groq after explicit consent; name/email/password are not included as profile fields. Notebook code or questions can themselves contain sensitive information.

**Upgrade:** The older shared `~/.modelclinic/history.sqlite3` is left unchanged and is not automatically assigned to any account. Re-upload earlier audits after signup rather than silently giving potentially shared history to the first user.

**Local installation.** The desktop launcher is a local portfolio version with email-as-identifier/password authentication, not a production cloud identity service. Email ownership verification, password recovery, HTTPS and a managed identity provider/storage setup are not included. Database files are not encrypted at rest; an operating-system administrator or someone with direct file access may read them. Do not expose the local Streamlit server publicly as-is. Accounts and their preferences persist on the same installation, not across devices. A local environment API key may be used by signed-in users of that local installation; sign-out clears any manually entered keys and consent.

Use **Compare** or **Search cells** only within your own account. For the CLI use `python modelclinic.py --help`. Synthetic fixtures in `examples/` are for tests.

## Hosted version

Deploy the main branch on Streamlit Community Cloud with Python 3.12 and `cloud_app.py` as the entry point. Keep `app.py` and the Windows launcher for local use. Hosted sign-in uses Supabase Auth. Online accounts and local accounts are separate. Never upload a local database to the repository.

The hosted app uses the project's public Supabase URL and publishable client identifier. Every audit and message request requires a user session. Database row policies check the authenticated user ID and enforce the same owner for each message and its parent audit. Notebook excerpts, embeddings, reports, file names and chat history persist in Supabase. Use the history view to remove a run and its conversations. The app never executes uploaded notebooks.

For a fork, create a separate Supabase project and apply the SQL in `supabase/migrations`. Replace the two public values in `cloud_app.py` with that project's URL and publishable key. Never use an admin or service-role key. Set the Auth site URL to the deployed HTTPS URL. With email confirmation enabled, configure email delivery for public signup. Supabase's built-in mail service is restricted to project team addresses.

### Shared AI for signed-in users

In Streamlit Community Cloud, open the app's **Settings → Secrets**. Set the top-level TOML value `GROQ_API_KEY = "YOUR_GROQ_KEY"` with a dedicated server key, then save. Keep the provider account on its free plan for a free-only deployment. Never commit the secret. The GitHub Actions secret of the same name is separate and only used for verification. Apply both migrations in order before enabling hosted AI.

Sign in, open an audit and choose **Ask ModelClinic → Use AI for my answers**. The switch starts off. Enabling it allows the app to share the question, up to four recent turns from that audit, preferences, selected findings and relevant code with Groq. Switch it off to use local answers. Sign out on shared devices.

Each account can submit 10 AI questions per day across tabs and devices. The counter resets at midnight in India (Asia/Kolkata). Supabase checks the signed-in user and reserves one question before contacting Groq. A submitted question counts even if the provider fails. Greetings, thanks and local questions are free. Tool selection and retries for the same question count once against the personal limit, but each provider call uses part of the shared Groq quota. The app falls back to local answers when the key is missing, the counter cannot be checked or either limit is reached. The counter stores only a user ID, day and count, independent of saved history.

## Check Groq

The **Verify Groq** workflow needs an Actions repository secret named `GROQ_API_KEY`. Run it from the Actions tab or use `python verify_groq.py` locally with that environment variable set. The script uses a generated Wine audit, never a saved user audit. It asks four questions through the real chat path and fails if any answer falls back to the offline route. The Python example is assembled locally. Groq explains why the order matters. The check requires exactly one parseable example for the code question and none for the other three.

## Training and verification

Run these commands from the project root after installing the runtime requirements.

```bash
python -m unittest -v
python -m training.benchmark
```

The benchmark runs on the packaged CPU models. The three synthetic holdout families contain 12 code cells each, with four queries per family. Recall@5 measures the fraction of relevant cells found among the top five for each query. The results in `training/results.json` cover this small test set only. The AST check is evaluated on the three preprocessing questions alone.

| Method | Mean Recall@5 on 12 questions |
|---|---:|
| MiniLM | 94.44% |
| Hybrid | 91.67% |
| Fine-tuned CodeBERT | 68.06% |
| FTS5 keyword search | 18.06% |

The default semantic retriever is MiniLM. CodeBERT ranks cells for preprocessing leakage, data splitting, training and evaluation. Its four outputs represent issue relevance. Training used 144 synthetic cells from 12 variations of two templates. The first 11 CodeBERT layers were frozen. The final transformer layer and multi-label classification head trained for nine epochs using weighted binary cross entropy. The held-out notebooks use separate templates. Validate on real annotated notebooks before drawing broader conclusions.

To rebuild the artifacts, use a separate Python 3.12 environment and a working copy. Run `python -m pip install -r training/requirements.txt`, then `python training/train.py` with internet access for base weights, and rerun the benchmark. Rebuilds create local ONNX files. Remove those local exports to use the bundled weights again. Increment VERSION in retrieval.py and rerun audits after changing model weights so indexes use the new encoders.

Model sources and modifications

- [Microsoft CodeBERT](https://huggingface.co/microsoft/codebert-base) at revision `3b0952feddeffad0063f274080e3c23d75e7eb39`, fine-tuned and converted to quantized ONNX. See models/CodeBERT-LICENSE.txt.
- [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, exported with masked mean pooling, normalization and ONNX quantization. See models/MiniLM-LICENSE.txt.
- The custom interface draws on [React Bits Particles](https://reactbits.dev/backgrounds/particles) and [Magic UI Border Beam](https://magicui.design/docs/components/border-beam). Manrope is bundled under the SIL Open Font License in ui/Manrope-LICENSE.txt.
