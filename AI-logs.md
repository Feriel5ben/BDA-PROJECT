Claude was used to structure the project main points,  prompt used :
"Hi Claude! I'm working on my MSc Business Data Analytics project. I've attached my proposal. I'll be working on this project over the next few weeks and I'd like your help with the analysis, Python coding and methodology. Please read my proposal first and help me plan the main steps."

Claude was used to know the files to be used , Prompt : I've downloaded the Olist dataset. Can you help me identify which files I need for my research and how to connect them?" 



Claude was used to vizualise the data : "I want to explore sales trends over time. Can you help me create some visualizations in Python?" 

Claude Helped with notebooks coding and feedbacks
Prompts used :

 "I've attached my feature engineering notebook.
Can you review how I build the weekly dataset and explain the role of each feature group?
I'm using historical orders, customer sentiment and delivery delay information.
Please check whether the features are correctly aligned with the week when the information becomes available. Point out any potential problems, but don't rewrite the entire notebook." 

"I'm concerned about data leakage in my forecasting project.
Can you review the leakage checks in my notebook and explain why they are important?
In particular, I want to understand the target check, the recomputation check and the truncation test.
Do you think these checks are sufficient for my forecasting setup? Please explain any additional risks you notice."

"I've attached my feature engineering notebook.
Can you review how I build the weekly dataset and explain the role of each feature group?
I'm using historical orders, customer sentiment and delivery delay information.
Please check whether the features are correctly aligned with the week when the information becomes available. Point out any potential problems, but don't rewrite the entire notebook."

"My supervisor recommended using several rolling test windows instead of a single train-test split.
Can you review my expanding-window validation approach?
Please explain how the training and testing periods work, why the data should not be shuffled, and why a gap is needed for longer forecasting horizons.
If you notice a problem in my implementation, suggest a focused correction."

"I've implemented two baseline forecasting methods: a naive last-week forecast and a four-week moving average.
is it important to compare more complex machine learning models against simple forecasting methods?
Please help me identify what I should discuss when interpreting the baseline results."

"I'm now working on my XGBoost experiments.
My notebook compares four feature configurations:

Model A: historical demand
Model B: historical demand + sentiment
Model C: historical demand + delivery delay
Model D: historical demand + sentiment + delivery delay

Can you review this experimental design and explain what each comparison allows me to investigate?
Please help me understand how these models answer my research question."

"I implemented random hyperparameter tuning for my XGBoost models.
Can you review the tuning procedure in my notebook?
I want to understand why tuning should happen inside the training data and why the test windows must remain untouched.
Please explain the role of the parameters I selected and suggest improvements only if they are justified by my dataset and validation setup."

"I've attached my XGBoost results.
Can you help me interpret the comparison between the baseline models and XGBoost?
Please focus on the research question: does customer sentiment improve demand forecasting?
Use my actual results and avoid making claims that are not supported by the evidence.
Help me identify the main findings and the limitations I should discuss in my report."


"I'm extending my forecasting experiments to two and four weeks ahead.
Can you review my approach and explain how the forecasting horizon changes the interpretation of the results?
Please check whether my validation setup correctly handles the longer horizons and whether the conclusions are consistent with my one-week experiment."

"I have several large Jupyter notebooks with many outputs, tables and visualizations. Since uploading all the files and images is difficult, I will share only the notebooks or relevant code sections.
Please focus on understanding the Python code, methodology, feature engineering, model configurations and evaluation procedures.
You do not need the original dataset or all generated visualizations to review the code structure.
If you need a specific output, table, variable or result to answer a question, please tell me exactly which one I should provide. 
but what I need is : Based on my notebooks, can you help me prepare a structured interpretation of my methodology and findings?
Please organize your feedback around:

Data preparation and feature engineering
Forecasting methodology
Model comparison
Sentiment analysis contribution
Explainability
Robustness and limitations

Use my actual implementation and results. I want to understand the strengths and weaknesses of my project before writing the final report."

chat link  : https://claude.ai/chat/aa84e329-1d93-4e28-95e8-9c26fe6f990e 