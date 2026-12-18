/* Knowledge base for the portfolio assistant.
   Every answer comes from the case studies on this site — nothing else.
   p: project id (null = general), t: topic, k: extra keywords, a: answer (HTML, authored here). */
window.HC_KB = {
  projects: {
    si:   { name: "SI Forecast Desk", url: "portfolio/si-forecast.html",
            re: /\b(si\b|si forecast|forecast|stock|trading|trader|backtest|market|lightgbm|lstm|arima|walk[- ]?forward|human rule|trading rule|machines? (beat|vs)|hit rate)/ },
    bank: { name: "Bank Churn Prediction", url: "portfolio/bank_churn.html",
            re: /\b(churn|bank|retention|customers? (leave|leaving)|threshold|roc|auc)/ },
    job:  { name: "NL Data Job Radar", url: "portfolio/job-radar.html",
            re: /\b(job|radar|visa|sponsor|\bind\b|cv\b|resume|motivation letter|salary|applications?|recruit)/ },
    deg:  { name: "DEGIRO P&L Analyzer", url: "portfolio/degiro-pnl.html",
            re: /\b(degiro|p&l|pnl|profit|loss|broker|fifo|realized|realised)/ },
    won:  { name: "Woning Scout", url: "portfolio/woning-scout.html",
            re: /\b(woning|housing|house|home|rent|rental|scam|fraud|landlord|apartment|funda|pararius)/ },
    chat: { name: "AI Troubleshooting Chatbot", url: "portfolio/ai_chatbot.html",
            re: /\b(troubleshoot|rag\b|faiss|retrieval|support (bot|chatbot)|sentence.?transformers?|minilm|chatbot project)/ },
    emb:  { name: "Text Embedding explainer", url: "portfolio/text_embedding.html",
            re: /\b(embedding|tf-?idf|bag of words|word2vec|glove|tweets?|cosine|synonym)/ },
    nn:   { name: "Neural Networks explainer", url: "portfolio/basic_neural_network.html",
            re: /\b(neural|xor|backprop|activation|numpy|perceptron|deep learning|gradient descent|neuron)/ }
  },

  topics: {
    results: /\b(results?|accura|auc|scores?|perform|metrics?|how well|numbers?|outcome|findings?|found|win|beat|best|conclu|answer|learn)/,
    method:  /\b(how|method|approach|models?|validat|train|pipeline|algorithm|process|steps?|built|build|design)/,
    stack:   /\b(stack|tech|tools?|languages?|librar|python|javascript|framework|built with|written in)/,
    limits:  /\b(limit|weak|bias|caveat|next steps?|improve|downside|risks?|shortcoming|future)/,
    demo:    /\b(demo|try|live|use it|play|open it)/,
    data:    /\b(data|dataset|features?|source|variables?|columns?|inputs?)/,
    why:     /\b(why|problem|motivat|purpose|goal|idea)/,
    business:/\b(recommend|business|action|should|decision|retention plan|takeaway)/
  },

  entries: [
    /* ---------------- general ---------------- */
    { p: null, t: "greet", re: /^(hi|hello|hey|good (morning|afternoon|evening)|hallo|안녕)\b/,
      a: "Hi! I can answer questions about Hyerin's projects — methods, results, tools and demos. Try one of the suggestions below." },
    { p: null, t: "about", re: /\b(who (is|are)|about (her|hyerin|you)|tell me about (her|hyerin|yourself)|background|introduce|profile)\b/,
      a: "Hyerin Chung works in <b>data science, machine learning and analytics</b>. Her portfolio covers predictive modelling (bank churn), time-series forecasting (a 15-year walk-forward backtest of 11 models), NLP (semantic search and retrieval-augmented chatbots) and practical data tools that run in the browser. She is <b>open to data science and analytics roles</b>." },
    { p: null, t: "contact", re: /\b(contact|email|e-mail|reach|linkedin|github|hire|hiring|interview|available|availability|get in touch|cv|resume)\b/,
      a: "You can reach Hyerin at <a href=\"mailto:hyerinchung98@gmail.com\">hyerinchung98@gmail.com</a>, on <a href=\"https://www.linkedin.com/in/hyerin-chung/\" target=\"_blank\" rel=\"noopener\">LinkedIn</a> or on <a href=\"https://github.com/hyerinchung\" target=\"_blank\" rel=\"noopener\">GitHub</a>. She is open to data science and analytics roles and happy to walk through any project in detail." },
    { p: null, t: "skills", re: /\b(skills?|stack|tech|tools?|languages?|technolog|what can she|experienced? (in|with)|know how)\b/,
      a: "<b>Machine learning:</b> classification and regression, XGBoost, LightGBM, random forest, neural networks, LSTM, ARIMA, hyperparameter search.<br><b>Evaluation:</b> walk-forward validation, ROC AUC and precision/recall, significance testing, multiple-testing correction, cost-aware backtests.<br><b>NLP &amp; LLMs:</b> text embeddings, FAISS semantic search, retrieval-augmented generation.<br><b>Data &amp; engineering:</b> Python, pandas, NumPy, scikit-learn, JavaScript, dashboards and SVG charts, CSV parsing, PDF generation." },
    { p: null, t: "list", re: /\b(projects?|portfolio|what (has she|have you|did she) (built|build|made|done)|work samples?|overview|list)\b/,
      a: "There are eight projects:<br>1. <a data-p=\"si\">SI Forecast Desk</a> — do machine forecasts beat human trading rules?<br>2. <a data-p=\"bank\">Bank Churn Prediction</a> — XGBoost, ROC AUC 0.860<br>3. <a data-p=\"job\">NL Data Job Radar</a> — visa/salary screening + tailored CVs<br>4. <a data-p=\"deg\">DEGIRO P&amp;L Analyzer</a> — live demo<br>5. <a data-p=\"won\">Woning Scout</a> — housing scam checker, live demo<br>6. <a data-p=\"chat\">AI Troubleshooting Chatbot</a> — RAG with FAISS<br>7. <a data-p=\"emb\">Text Embedding explainer</a><br>8. <a data-p=\"nn\">Neural Networks explainer</a> — XOR in NumPy" },
    { p: null, t: "best", re: /\b(best|favou?rite|strongest|most impressive|highlight|flagship|start with|where should i start|recommend.* project)\b/,
      a: "The flagship is the <a data-p=\"si\">SI Forecast Desk</a>: 11 models, 16 stocks, five horizons and a 15-year walk-forward test with proper significance testing. For a classic business ML case, see <a data-p=\"bank\">Bank Churn Prediction</a> (tuned XGBoost, ROC AUC 0.860, plus a threshold-based retention plan)." },
    { p: null, t: "approach", re: /\b(approach|philosoph|how (does she|do you) work|way of working|principles?|process)\b/,
      a: "Three principles run through the work: <b>start from the decision</b> (every model answers a concrete question and ends with a recommendation), <b>validate honestly</b> (held-out tests, walk-forward training, baselines, multiple-testing correction) and <b>ship something usable</b> (a dashboard or tool, not only a notebook)." },
    { p: null, t: "demo", re: /\b(demos?|try (it|something)|live|interactive|play with)\b/,
      a: "Two projects have live demos you can use right now: the <a href=\"{root}demos/degiro-pnl/\" target=\"_blank\" rel=\"noopener\">DEGIRO P&amp;L Analyzer</a> (loads with sample trades) and <a href=\"{root}demos/woning-scout/\" target=\"_blank\" rel=\"noopener\">Woning Scout</a> (try the built-in scam example)." },
    { p: null, t: "meta", re: /\b(this (chat|bot|assistant)|who are you|are you (an? )?(ai|bot|human|gpt|chatgpt)|how do you work|how were you built|what are you)\b/,
      a: "I'm a small retrieval assistant that runs entirely in your browser. I match your question against a knowledge base written from this portfolio's case studies and reply only when the match is strong enough — otherwise I say I don't know. It's the same \"retrieve first, answer above a threshold\" idea as the <a data-p=\"chat\">AI Troubleshooting Chatbot</a>, without sending your question anywhere." },
    { p: null, t: "personal", re: /\b(salary expectations?|expected salary|her salary|notice period|start date|when can she start|where does she live|location|based|relocat|nationality|visa status|work permit|age|how old|years of experience|experience level|seniority|current (job|role|employer)|education|degree|university|graduat|references?)\b/,
      a: "That's not something this portfolio covers, and I'd rather not guess. Please ask Hyerin directly at <a href=\"mailto:hyerinchung98@gmail.com\">hyerinchung98@gmail.com</a> or on <a href=\"https://www.linkedin.com/in/hyerin-chung/\" target=\"_blank\" rel=\"noopener\">LinkedIn</a>." },
    { p: null, t: "thanks", re: /^(thanks|thank you|thx|cheers|great|nice|cool|awesome|ok(ay)?|perfect)\b/,
      a: "You're welcome! Ask anything else about the projects, or reach Hyerin at <a href=\"mailto:hyerinchung98@gmail.com\">hyerinchung98@gmail.com</a>." },

    /* ---------------- SI Forecast Desk ---------------- */
    { p: "si", t: "summary", k: "overview what is about question",
      a: "The <b>SI Forecast Desk</b> tests whether machine-learned stock forecasts (SI) predict price direction better than the rules people commonly use. It covers <b>16 US tech and growth stocks</b>, <b>five horizons</b> (1 min, 5 min, 30 min, 1 h, 1 day) and <b>11 models</b>, validated walk-forward over up to 15 years. Short answer: machines win on direction by a hair, but not by enough to make money after costs." },
    { p: "si", t: "results", k: "hit rate accuracy beat human rules 15 years long term significant",
      a: "Over <b>2012–2026</b> (3,706 trading days, 43,345 forecasts): logistic regression hit <b>51.8%</b>, ridge, random forest, XGBoost and LightGBM about <b>51.0%</b> — all significantly above 50% after Holm correction. The human rules did slightly worse than a coin flip: moving-average rule <b>49.7%</b>, momentum <b>49.5%</b>. The always-up baseline scored <b>52.4%</b> because these stocks rose a lot." },
    { p: "si", t: "business", k: "money profit return trade costs alpha hold buy and hold make money",
      a: "No. Trading only on \"up\" forecasts (long-only, after costs) earned at best <b>+20.5% a year</b> (logistic regression), versus <b>+42.6%</b> for simply holding all 16 stocks — every model had negative alpha against holding, and long-short versions lost money. Interestingly the moving-average rule earned <b>+18.5%</b>, more than most machine models despite a worse hit rate." },
    { p: "si", t: "bear", k: "2022 bear market crash covid falling down drawdown protect",
      a: "The models helped in falling markets. In the <b>2022 bear market</b>, holding lost <b>−36.2%</b> while logistic regression lost only <b>−22.2%</b> (moving-average rule −24.5%, LightGBM −26.8%, XGBoost −30.8%), because sitting in cash on \"down\" forecasts cut losses. In normal markets, missing the up-days cost far more." },
    { p: "si", t: "intraday", k: "intraday minute 1 minute 5 minute 30 minute hour short term",
      a: "Intraday: at <b>1 and 5 minutes</b> machines hit 51–51.5% (statistically significant) but trading costs were <b>6–13× the edge</b>. At <b>30 minutes</b> ridge regression reached 52.4%, the best intraday result. At <b>1 hour</b> every machine model was worse than the baseline. Of 40 model–horizon combinations, <b>none</b> passed the bar for real use." },
    { p: "si", t: "method", k: "walk forward validation train window retrain significance holm features",
      a: "Every model is trained only on a past window (250 trading days for daily), forecasts the next block, is scored, then the window slides forward — no future data can leak in. Daily models retrain every five trading days. Scoring uses <b>per-day p-values</b> (stocks move together), <b>Holm and Benjamini-Hochberg correction</b>, and P&amp;L after costs of 0.02%–0.10% per trade." },
    { p: "si", t: "data", k: "features inputs cross stock market spy qqq rsi volatility",
      a: "Features use only values known at forecast time: the stock's own recent returns, momentum, volatility ratio, RSI, gaps and volume spikes; market moves (SPY, QQQ, SOXX, XLK); <b>cross-stock influence</b> — the other stocks' moves weighted by 60-day correlation; and trading signals like momentum bursts, market breadth and pair-spread z-scores. Returns are scaled by each stock's volatility." },
    { p: "si", t: "stack", k: "models lightgbm xgboost lstm arima logistic ridge random forest",
      a: "Models: LightGBM (with and without cross-stock features), XGBoost, random forest, logistic regression, ridge regression, an LSTM, ARIMA and a median consensus — against a moving-average rule, momentum and an always-up baseline. Built in Python, with a web dashboard (forecast, backtest, daily report and docs tabs)." },
    { p: "si", t: "limits", k: "survivorship bias proxy paid data",
      a: "Main limitations: <b>survivorship bias</b> (the 16 stocks are today's winners, which inflates buy-and-hold — the conclusion that models trail holding doesn't depend on it), <b>proxy humans</b> (chart rules stand in for people's real calls) and <b>missing data</b> (order-book depth and quality news need paid feeds)." },

    /* ---------------- Bank churn ---------------- */
    { p: "bank", t: "summary", k: "overview what is about",
      a: "<b>Bank Churn Prediction</b> predicts which of 10,000 bank customers will leave. It combines EDA, a neural network, random forest and XGBoost (with hyperparameter search), and ends with a threshold analysis that turns model scores into a retention plan. The best model, tuned XGBoost, reached <b>ROC AUC 0.860</b>." },
    { p: "bank", t: "results", k: "accuracy auc precision recall f1 best model xgboost compare",
      a: "On 2,000 held-out customers: <b>tuned XGBoost</b> — accuracy 85.9%, ROC AUC <b>0.860</b>, F1 0.571; XGBoost 0.859; tuned random forest 0.847; random forest 0.841; neural network 0.839. Note that predicting \"nobody leaves\" already gives 79.6% accuracy, so AUC and recall are the more honest measures." },
    { p: "bank", t: "data", k: "eda findings germany age products inactive gender balance churn rate",
      a: "Key EDA findings: overall churn is <b>20.4%</b>. Churn is <b>32.4% in Germany</b> vs ~16% in France and Spain, <b>26.9%</b> for inactive members vs 14.3% for active ones, and <b>56%</b> for ages 51–60. Most striking: customers with <b>3 products churn 83%</b> and with <b>4 products 100%</b>, while 2-product customers churn only 7.6%." },
    { p: "bank", t: "importance", k: "feature importance drivers why predict important",
      a: "In the tuned XGBoost model, <b>number of products</b> (36%), <b>age</b> (18%) and <b>active membership</b> (17%) account for about 70% of feature importance. Salary, tenure and credit-card ownership barely matter." },
    { p: "bank", t: "business", k: "threshold retention plan recommend action call",
      a: "At the default 0.5 cut-off the model catches only 46% of leavers. Lowering the threshold to <b>0.30</b> flags 437 of 2,000 customers and reaches <b>63% of all leavers</b>, with 59% of flagged customers being real leavers. Recommendations: investigate the 3–4 product bundle, re-engage inactive members, focus on ages 41–60 and Germany." },
    { p: "bank", t: "method", k: "preprocessing split tuning randomizedsearchcv hyperparameter",
      a: "Identifiers were dropped, gender and geography label-encoded, and a credit-score band added. Data was split 80/20, stratified. Random forest and XGBoost were tuned with <b>RandomizedSearchCV</b> (30 combinations, 3-fold CV, optimising ROC AUC); the neural network is a 32-16 MLP on standardised inputs. Best XGBoost: 200 trees, depth 4, learning rate 0.05." },
    { p: "bank", t: "stack", k: "tools libraries",
      a: "Python with pandas, scikit-learn (random forest, MLP, RandomizedSearchCV) and XGBoost." },
    { p: "bank", t: "limits", k: "next steps imbalance shap calibration",
      a: "Next steps: handle the class imbalance explicitly (class weights or resampling), calibrate the probabilities, and use SHAP values to explain why individual customers are flagged." },

    /* ---------------- Job Radar ---------------- */
    { p: "job", t: "summary", k: "overview what is about",
      a: "<b>NL Data Job Radar</b> helps an international candidate apply for data jobs in the Netherlands. It checks each employer against the <b>IND register of recognised sponsors</b>, compares the salary with the highly skilled migrant threshold, scores the fit 0–100, and writes a <b>tailored CV and motivation letter</b> exported as PDF." },
    { p: "job", t: "method", k: "how works filters sponsor salary threshold match score",
      a: "Each job gets labels for <b>sponsor</b> (sponsor / not / check needed), <b>salary</b> vs the threshold (€3,122 a month under the 2026 rules used), Dutch-language requirement and commute, plus a match score with \"what fits\" and \"gaps and how to close them\". Jobs move through a pipeline: new → saved → applied → interview → offer." },
    { p: "job", t: "results", k: "letter cv generate llm never invent",
      a: "The language model writes a 250–350-word motivation letter and reorders and rephrases the base LaTeX CV to mirror the job, on one page — under a strict rule to <b>never invent</b> employers, numbers, tools or degrees. Any job description pasted from LinkedIn, Indeed or a company site produces both documents." },
    { p: "job", t: "stack", k: "pdf writer javascript claude database engineering",
      a: "Built in JavaScript with Claude for the writing. Highlights: a <b>PDF generator written from scratch</b> (Helvetica metrics, shrinks the font until the CV fits one page, keeps text selectable for ATS), live editing with a CV preview, a one-click background refresh, and a shared database that syncs across devices." },
    { p: "job", t: "demo", k: "private live see",
      a: "The live tracker isn't public because it contains real CVs and application notes. The case study describes the system and shows an interface sketch with placeholder jobs." },

    /* ---------------- DEGIRO ---------------- */
    { p: "deg", t: "summary", k: "overview what is about",
      a: "The <b>DEGIRO P&amp;L Analyzer</b> turns a DEGIRO transactions export into realized profit and loss by day, week, month and stock — something the broker app doesn't show directly. It runs entirely in the browser; the file is never uploaded." },
    { p: "deg", t: "method", k: "fifo parsing csv calculate",
      a: "A robust parser handles comma or semicolon separators, English or Dutch headers and European or US number formats. Each purchase becomes a lot; sales are matched to the <b>oldest lots first (FIFO)</b>, and realized P&amp;L is proceeds minus the cost of exactly those shares, fees included. Unmatched sales are reported, not guessed." },
    { p: "deg", t: "results", k: "features views calendar charts",
      a: "Views: headline realized P&amp;L with win rate and fees, a <b>P&amp;L calendar</b> with weekly totals and per-stock hover details, daily/weekly/monthly bar charts, return per stock, and open positions with unrealized P&amp;L once you enter a price." },
    { p: "deg", t: "demo", k: "try live",
      a: "Yes — the <a href=\"{root}demos/degiro-pnl/\" target=\"_blank\" rel=\"noopener\">live demo</a> loads with fictional sample trades, and you can drop in your own DEGIRO CSV (it stays in your browser)." },
    { p: "deg", t: "stack", k: "javascript svg no library",
      a: "Vanilla JavaScript with hand-built SVG charts — no chart library and no server." },

    /* ---------------- Woning Scout ---------------- */
    { p: "won", t: "summary", k: "overview what is about",
      a: "<b>Woning Scout</b> makes house hunting in the Netherlands safer: it searches only <b>trusted platforms</b> by city and budget, and checks a listing for classic rental-fraud patterns before you send money." },
    { p: "won", t: "method", k: "signals rules score scam check how detect",
      a: "Two layers: <b>domain rules</b> (strict allow-list of platforms, known scam-prone sites excluded, look-alike punycode domains flagged) and <b>eight weighted text signals</b> in English and Dutch — e.g. money before a viewing, landlord abroad, keys by post, untraceable payment, moving to WhatsApp. The verdict is <i>excluded</i>, <i>be careful</i> or <i>no obvious signals</i>, with every reason listed." },
    { p: "won", t: "results", k: "cities platforms coverage",
      a: "It covers <b>14 cities</b> for rent and purchase and builds search links for Pararius, Funda, Huurwoningen and Kamernet (rent) or Funda and Jaap (buy). Design choices: explainable over clever, and deny-by-default for unknown sites." },
    { p: "won", t: "demo", k: "try live",
      a: "Try the <a href=\"{root}demos/woning-scout/\" target=\"_blank\" rel=\"noopener\">live demo</a> — the \"Try a scam example\" button fills in a typical scam message and shows the verdict." },
    { p: "won", t: "stack", k: "javascript svg map",
      a: "Vanilla JavaScript with an SVG map of the Netherlands; the scam check runs entirely in the browser." },

    /* ---------------- AI Chatbot ---------------- */
    { p: "chat", t: "summary", k: "overview what is about",
      a: "The <b>AI Troubleshooting Chatbot</b> helps users fix common product issues. It refines the question, searches a knowledge base by meaning, answers from the retrieved documents (RAG), and falls back to a general LLM only when nothing scores above a threshold." },
    { p: "chat", t: "method", k: "flow embeddings vector search faiss threshold",
      a: "Flow: question → refinement → <b>vector search</b> → RAG answer if the best similarity is above a threshold, otherwise an LLM fallback. Documents are embedded with <b>all-MiniLM-L6-v2</b> (384 dimensions), normalised, and searched with a FAISS inner-product index, which equals cosine similarity." },
    { p: "chat", t: "results", k: "score example similarity",
      a: "In the example search, the right document scored <b>0.91</b> against <b>0.53</b> for the runner-up, even though the query shared only two words with it — the gap the threshold relies on." },
    { p: "chat", t: "stack", k: "tools libraries",
      a: "Python with Sentence-Transformers, FAISS and a GPT model for generation." },

    /* ---------------- Text embedding ---------------- */
    { p: "emb", t: "summary", k: "overview what is about",
      a: "The <b>Text Embedding explainer</b> walks through bag-of-words, TF-IDF, word vectors (Word2Vec, GloVe) and sentence transformers, and tests them on short airline tweets." },
    { p: "emb", t: "results", k: "experiment finding tweets similarity synonym",
      a: "Both bag-of-words and TF-IDF found the obvious match, but ranked a <b>happy</b> tweet above an <b>angry</b> one about delays because it shared the words \"my\" and \"flight\". And \"the movie was fantastic\" vs \"I loved this film\" scored a TF-IDF cosine of exactly <b>0.0</b>. Sparse vectors match words; dense embeddings match meaning." },
    { p: "emb", t: "method", k: "choose which embedding when",
      a: "Rule of thumb from the write-up: TF-IDF for keyword search and baselines; word vectors for lightweight similarity; sentence transformers for semantic search, RAG and clustering. Start with TF-IDF as a baseline and check that a sentence model actually improves results on your data." },

    /* ---------------- Neural networks ---------------- */
    { p: "nn", t: "summary", k: "overview what is about",
      a: "The <b>Neural Networks explainer</b> covers neurons, weights and biases, activation functions, layers, the forward pass, loss, backpropagation and gradient descent — then implements a <b>2-4-1 network in plain NumPy</b> that learns XOR." },
    { p: "nn", t: "results", k: "xor loss training predictions",
      a: "Training loss went from <b>0.253</b> at epoch 0 to <b>0.0007</b> at epoch 5,000, with a plateau for the first ~500 epochs before the network \"found\" the pattern. Final predictions: 0.022, 0.975, 0.972, 0.027 for targets 0, 1, 1, 0." }
  ],

  suggestions: {
    start: ["What projects has Hyerin built?", "Do machines beat human trading rules?", "Best result of the churn model?", "What's her tech stack?", "How can I contact her?"],
    si:   ["Does it make money?", "How was it validated?", "What about 2022?", "Limitations?"],
    bank: ["What drives churn?", "What threshold do you recommend?", "How were models tuned?"],
    job:  ["How does the filtering work?", "How is the PDF made?", "Can I see it live?"],
    deg:  ["How does FIFO work here?", "Can I try it?"],
    won:  ["Which scam signals does it check?", "Can I try it?"],
    chat: ["How does retrieval work?", "What were the scores?"],
    emb:  ["What did the experiment show?", "Which embedding should I use?"],
    nn:   ["What were the training results?"]
  }
};
