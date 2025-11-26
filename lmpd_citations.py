#import packages and data

'''
To Do: 
1. Add a something that tells the user what the overall pct of citations is - COMPLETE
2. Add % of total to stacked bar labels - COMPLETE
3. Match proportion with ticket ot the red color of the stacked bar - COMPLETE
4. Add multi select for model feautres - COMPLETE
5. Add algorithm selection radio - COMPLETE
6. Add a train test split option
7. Add Train button - COMPLETE
8. Add performance stats output with confusion matrix
'''



import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score,accuracy_score
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# import shap

#format strreamlit
st.set_page_config(
    page_title = "Louisville Metro Traffic Stop EDA & Prediction",
    layout='wide',
    initial_sidebar_state = 'expanded'
)

# --- INIT SESSION STATE Variables ---
#these are variables that persist between runs because every click reruns the script so local vars are lost

if "model_trained" not in st.session_state:
    st.session_state.model_trained = False

if "model" not in st.session_state:
    st.session_state.model = None

if "selected_features_state" not in st.session_state:
    st.session_state.selected_features_state = []

if "best_accuracy" not in st.session_state:
    st.session_state.best_accuracy = None

if "current_model_accuracy" not in st.session_state:
    st.session_state.current_model_accuracy = None

#________________________________________________________________________________________________________
# INGEST DATA
# _______________________________________________________________________________________________________ 


#data staged in public github to prevent issues with changes to the data source
# note original data was queried here:https://data.louisvilleky.gov/datasets/LOJIC::louisville-metro-ky-lmpd-stops-data-from-2009-12-12-2021/explore
# this data was filtered to years 2015 to 2017 (see EDA notebook here: https://colab.research.google.com/drive/1QzzflL2-merUSTJ7HlQBTZLLkZqGNnCJ?usp=sharing)

@st.cache_data
def load_data(url):
    df = pd.read_csv(url)
    #make the columns lower case - personal coding preference
    df.columns = df.columns.str.lower()
    df.columns = df.columns.str.replace(' ','_')
    #basic cleaning
    #process the date and time columns
    df['activity_date'] = pd.to_datetime(df['activity_date'])
    df['activity_time_delta'] = pd.to_timedelta(df['activity_time'])
    #combine the date and time to get a combined datetime that can be sorted and parsed using a single column
    df['activity_datetime'] = df['activity_date'] + df['activity_time_delta']
    #drop the timedelta column
    df  =df.drop('activity_time_delta',axis=1)
    #create time series features
    df['year'] = df['activity_datetime'].dt.year
    df['month'] = df['activity_datetime'].dt.month
    df['month_name'] = df['activity_datetime'].dt.month_name()
    df['day'] = df['activity_datetime'].dt.day #do dates near the end of the month have higher representation for ticket quota reasons?
    df['weekday'] = df['activity_datetime'].dt.weekday
    df['weekday_name'] = df['activity_datetime'].dt.day_name()
    df['hour'] = df['activity_datetime'].dt.hour

    #sort the time series name fields
    # Define the custom order
    wkday_order = ['Sunday',
         'Monday',
         'Tuesday',
         'Wednesday',
         'Thursday',
         'Friday',
         'Saturday']

    # sort wwekday name
    df['weekday_name'] = pd.Categorical(df['weekday_name'], categories=wkday_order, ordered=True)

   
    mth_order = [
        'January',
        'February',
        'March',
        'April',
        'May',
        'June',
        'July',
        'August',
        'September',
        'October',
        'November',
        'December'
    ]

    # sort month name
    df['month_name'] = pd.Categorical(df['month_name'], categories=mth_order, ordered=True)

    #create a binary for our dv
    df['warning_binary'] = np.where(df.activity_results != 'CITATION ISSUED',1,0)

    #lets' combine division and beat so that they are distinct
    df['beat'] = df['activity_division'].str.split(' ').str[0] +' ' +df['activity_beat']


    return df 

url = r"https://raw.githubusercontent.com/davidgoins236/public/refs/heads/main/lmpd_df_2015_to_2017.csv"
df = load_data(url)


#________________________________________________________________________________________________________
# Build Initial Documentation
# _______________________________________________________________________________________________________

st.title("Objective: Explore real-world traffic stop outcomes through EDA & predictive modeling")
st.markdown(
    """
    
    1. Explore features with data visualization.
    2. Select model features.
    3. Select algorithm.
    4. Train & Evaluate your model
    5. Optional - build an example stop by selecting feature values then use your model to estiamte probability of citation.
    
    """
)

show_data = st.checkbox('Show Raw Data')
if show_data:
    st.subheader("Raw Data")
    st.dataframe(df)

st.subheader("Warning")
st.markdown(
    '''
    This model analyzes historical traffic-stop data from Louisville Metro Police Department. The dataset may reflect structural inequities, enforcement patterns, and human bias, any predictions generated by the model can also reproduce those patterns.
The model does not determine what "should" happen — it only reflects what has happened. Users should interpret results carefully and avoid using them to justify or reinforce policing decisions.
    '''
)

#add some documentation
with st.sidebar:
    st.header("Instructions")
    st.markdown(
        """
        **This app allows you to model traffic outcomes using real data collected by the LMPD between 2015 and 2017**
        - Dependent variable is binary: Citation Issued vs Warning
        - Explore the data by selecting and plotting variables below
        - Select features for the model
        - Select one of the built in algorithms
        - Train & evaluate your model
        - Optional: build a test case by selecting states for your features and review the predcited probabilities of a warning or citation.
        
"""
    )

with st.expander("Data Source Details"):
    st.write("""
             Data queried from https://data.louisvilleky.gov/datasets/LOJIC::louisville-metro-ky-lmpd-stops-data-from-2009-12-12-2021/explore effective 2025-11-25
             - Filtered between 2015 and 2017 (see full EDA for details: https://colab.research.google.com/drive/1QzzflL2-merUSTJ7HlQBTZLLkZqGNnCJ?usp=sharing)
             - Data stored in a public github repo to prevent errors due to source updates
             - Louisville Metro Police Department Beat Map: https://www.lmpd.gov/159/Division-Maps
             """
    )




#________________________________________________________________________________________________________
#  FUNCTIONS
# _______________________________________________________________________________________________________
# create a function to explore cardinality of an object variable
def stacked_bars_citation(df,categorical,h=500,w=800):

  # this function creates some stacked bars to help visulaize hte proportions of each categorical variable that received a warning vs citaiont
  # color map was recommended by this article as color blind inclusive https://www.datylon.com/blog/data-visualization-for-colorblind-readers (my vp is colorblind so I'm using this a lot)
  agg_df = df.groupby([categorical,'activity_results']).agg(
      n = ('activity_datetime','count')
      ).reset_index()


  title = f'Warning vs Citation by {categorical.title().replace("_"," ")}'

  fig1 = px.bar(agg_df,x=categorical,
               y='n',
               color = 'activity_results',
               title =title,
              color_discrete_map={'CITATION ISSUED':'#E57A77',
                                  'WARNING':'#3D56A5'},
               height=h,
               width=w,
               template='ggplot2',
               )
  fig1.update_layout(
      xaxis_title=categorical.title(),
      yaxis_title='Count',
      legend_title='',
  )
  fig1.update_layout(
    legend=dict(
        orientation="h",  # Set orientation to horizontal
        xanchor="center", # Anchor the legend's x-position to its center
        x=0.5,            # Position the legend horizontally in the middle of the plot area
        yanchor="bottom", # Anchor the legend's y-position to its bottom
        y=1.02            # Position the legend slightly above the top of the plot area
    )
)
  # show proportions

  agg_df2 = df.groupby([categorical]).agg(
      pct = ('warning_binary','mean')
      ).reset_index()


  title = f'Warning % by {categorical.title().replace("_"," ")} '
  fig2 = px.bar(agg_df2,x=categorical
                ,y='pct'
                ,text='pct'
                ,height=h
                ,width=w
                ,title=title
                ,template='ggplot2',
                )
  fig2.update_layout(
      xaxis_title=categorical.title(),
      yaxis_title=' ')
  fig2.layout.yaxis.tickformat=',.0%'
  fig2.update_traces(marker_color='#3D56A5')
  fig2.update_traces(texttemplate='%{text:.1%}', textposition='auto')

  agg_df3 = df.groupby([categorical]).agg(
      pct = ('activity_datetime','count')
      ).reset_index()\
    .assign(pct_of_sample = lambda x: x.pct/df.activity_datetime.count())
  fig3=px.bar(agg_df3,
    x= categorical,
    y='pct_of_sample',
    height=h,
    width=w,
    text='pct_of_sample',
    title= f"Percent of Total Sample by {categorical}",
    template='ggplot2',
    )
  fig3.update_layout(
      xaxis_title=categorical.title(),
      yaxis_title=' ')
  fig3.update_traces(texttemplate='%{text:.1%}', textposition='auto')
  fig3.update_traces(marker_color='grey')
  


  return fig1,fig2,fig3
 
def evaluate_model(model_name,y_test,yhat):
  '''
  define an evaluation function that we can reuse
  because our DV is imbalanced we need to include F1 score & a confusion matrix because the accuracy can be misleading
  '''
  accuracy = accuracy_score(y_test, yhat)
  precision = precision_score(y_test, yhat)
  recall = recall_score(y_test, yhat)
  f1 = f1_score(y_test, yhat)

#   print(f'Model: {model_name}')
#   print(f"Accuracy (correct predictions/total predictions):{accuracy}")
#   print(f'Precision (true positives/total positive predictions): {precision}')
#   print(f'Recall (% of positives correctly classified): {recall}')
#   print(f'F1 (balances precision and recall): {f1}')

  results = [model_name,accuracy,precision,recall,f1]
  fig, ax = plt.subplots(figsize=(4,4),dpi=400)
  display = ConfusionMatrixDisplay.from_predictions(y_test, yhat, normalize='true',colorbar=False)
  display.plot(ax=ax)
#   plt.tight_layout()
  return results, fig



#________________________________________________________________________________________________________
#  EDA UX
# _______________________________________________________________________________________________________
#show overall percentage
overall_pct = df.warning_binary.mean()
st.title('Explore the Data')
st.header('Target Variable: Warning (vs Citation) - Overall Sample Percentages')
col1,col2=st.columns(2)
with col1:
    html_content1 = f"""
    <div style="background-color:#3D56A5; padding:30px; border-radius:15px; text-align:center; color:white; font-size:60px; font-weight:700;">
        {overall_pct:.0%} Warnings
    </div>
    """
    st.markdown(html_content1, unsafe_allow_html=True)
with col2:
    html_content2 = f"""
        <div style="background-color:#E57A77; padding:30px; border-radius:15px; text-align:center; color:white; font-size:60px; font-weight:700;">
            {1-overall_pct:.0%} Citations
        </div>
        """

    st.markdown(html_content2, unsafe_allow_html=True)

feature_dictionary = {
    'Officer Gender':'officer_gender',
    'Officer Race':'officer_race',
    'Officer Age Range':'officer_age_range',
    'Activity Division':'activity_division',
    'Activity Beat':'beat',
    'Driver Gender':'driver_gender',
    'Driver Race':'driver_race',
    'Driver Age Range':'driver_age_range',
    'Month':'month_name',
    'Weekday':'weekday_name',
    'Hour':'hour'


}
feature = st.selectbox(
    'Select a Feature to Explore',
    options=['Select Column']+list(feature_dictionary.keys())
    )

if feature != 'Select Column':
    #st.subheader(f"selected column = {feature_dictionary[feature]}")
    fig1,fig2,fig3 = stacked_bars_citation(df,feature_dictionary[feature],h=500,w=650)
    col1,col2,col3=st.columns(3)
    with col1:
        st.plotly_chart(fig1,use_container_width=False)
    with col2:
        st.plotly_chart(fig2,use_container_width=False)
    with col3:
        st.plotly_chart(fig3,use_container_width=False)
else:
    st.info("Please Select a Feature from the Drop Down Above")
#________________________________________________________________________________________________________
#  Feature & Model Selection
# _______________________________________________________________________________________________________
model_type_list = [
    'Logistic Regression',
    'Decision Tree Classifier',
    'Random Forest Classifier'
]

st.title("Configure your Model")
st.subheader('Select Features')
selected_features = st.multiselect(
    "Select Features",
    options=list(feature_dictionary.keys())
)
st.subheader('Select Classification Algorithm')
model_selection = st.radio(
    'Select Model',
    options = ['-Select Model-'] + model_type_list
)

#________________________________________________________________________________________________________
#  Model Training & Evluation
# _______________________________________________________________________________________________________
train = st.button('Train Model')
best_accuracy = 0

def init_model(model_name):
    '''
    this takes a string and returns a model object, had to create this class to make it all work in a pipeline
    '''
    if model_name == 'Logistic Regression':
        return LogisticRegression(max_iter=1001)
    elif model_name == 'Decision Tree Classifier':
        return DecisionTreeClassifier(max_depth=10, random_state=1985)
    elif model_name == 'Random Forest Classifier':
        return RandomForestClassifier(
                        n_estimators=100,       # number o trees
                        random_state=1985 #I'm this old
                    )
    else:
        raise ValueError("Function doesn't expect this model selection")

if train:
    if model_selection == '-Select Model-':
        st.error('You must select a model type above before training.')
    elif len(selected_features)==0:
        st.error('You must select at least one feature (recommend reviewing EDA above for feature selection)')
    else:
        st.success(f"Running {model_selection} with {', '.join(selected_features)}")

        #define x & y + train test split
        #get a list of x var names
        st.success(f'Defining Feature Set with {len(selected_features)} Features, Dummy Coding Variables, Conducting Train Test Split')
        x_vars = [feature_dictionary[key] for key in selected_features]
        X = df.copy()[x_vars]
        y = df.copy()['warning_binary']

        #build our preprocessor and pipeline
        preprocessor = ColumnTransformer(
            transformers = [
                ('cat',OneHotEncoder(handle_unknown='ignore'),x_vars)
            ],
            remainder='drop'
        )
        clf = Pipeline(
            steps=[
                ('preprocess',preprocessor),
                ('model',init_model(model_selection))
            ]
        )

        X_train,X_test,y_train,y_test=train_test_split(
            X[x_vars],
            y,
            test_size=.2,
            random_state = 1985,
        )

        #fit and predict 
        st.success("Fitting the Model - This may take a few minutes")
        clf.fit(X_train,y_train)

        #add these variables to the session state so that they aren't forgotten on teh next click
        st.session_state.model_trained = True    
        st.session_state.model = clf
        st.session_state.selected_features_state = selected_features

        yhat = clf.predict(X_test)
        #show our results    
        st.success("Success!") 
        
        results, cf_fig = evaluate_model(clf,y_test,yhat)

        # First training OR improved accuracy
        if st.session_state.best_accuracy is None or results[1] > st.session_state.best_accuracy:
            st.session_state.best_accuracy = results[1]
            st.success(f"New Best Accuracy Acheived at: {results[1]:0%}")
            best_accuracy = results[1]

        # if best_accuracy > 0:
        #     html_content = f"""
        #         <div style="background-color:#3D56A5; padding:30px; border-radius:15px; text-align:center; color:white; font-size:60px; font-weight:700;">
        #             Best Accuracy: {best_accuracy:.1%}
        #         </div>
        #         """
        #     st.markdown(html_content, unsafe_allow_html=True)

        if st.session_state.best_accuracy is not None:
            st.markdown(
                f"""
                <div style="background-color:#3D56A5; padding:30px; border-radius:15px;
                    text-align:center; color:white; font-size:60px; font-weight:700;">
                    Best Accuracy: {st.session_state.best_accuracy:.1%}
                </div>
                """,
                unsafe_allow_html=True,
            )

        
        st.session_state.current_model_accuracy = results[1]
        st.markdown(
            f"""
            <div style="background-color:#3D56A5; padding:30px; border-radius:15px;
                text-align:center; color:white; font-size:60px; font-weight:700;">
                Current Model Accuracy: {st.session_state.current_model_accuracy:.1%}
            </div>
            """,
            unsafe_allow_html=True,
        )

        

        st.header("Validation Results")
        acc,precision,recall,f1 =st.columns(4)
        with acc:
            html_content = f"""
            <div style="background-color:#3D56A5; padding:30px; border-radius:15px; text-align:center; color:white; font-size:60px; font-weight:700;">
                Accuracy: {results[1]:.0%}
            </div>
            """
            st.markdown(html_content, unsafe_allow_html=True)
        with precision:
            html_content = f"""
                <div style="background-color:#3D56A5; padding:30px; border-radius:15px; text-align:center; color:white; font-size:60px; font-weight:700;">
                    Precision: {results[2]:.0%}
                </div>
                """
            st.markdown(html_content, unsafe_allow_html=True)
        with recall:
            html_content = f"""
                <div style="background-color:#3D56A5; padding:30px; border-radius:15px; text-align:center; color:white; font-size:60px; font-weight:700;">
                    Recall: {results[3]:.0%}
                </div>
                """
            st.markdown(html_content, unsafe_allow_html=True)
        with f1:
            html_content = f"""
                <div style="background-color:#3D56A5; padding:30px; border-radius:15px; text-align:center; color:white; font-size:60px; font-weight:700;">
                    F1: {results[3]:.0%}
                </div>
                """
            st.markdown(html_content, unsafe_allow_html=True)
        
        #show our confusion matrix
        st.pyplot(cf_fig,use_container_width=False)
#________________________________________________________________________________________________________
#  Explore Predictions
# _______________________________________________________________________________________________________

if st.session_state.model_trained and st.session_state.model is not None:
    clf = st.session_state.model
    selected_features_for_scenario = st.session_state.selected_features_state
    
    st.title("Explore Predictions")
    st.header("Select feature values of an example traffic stop - then select 'Predict'")

    inputs = {}

    # build selectboxes for each feature the user trained on
    for friendly_name in selected_features_for_scenario:
        col_name = feature_dictionary[friendly_name]  # map UI label -> real df column
        options = df[col_name].dropna().drop_duplicates().tolist()
        inputs[col_name] = st.selectbox(friendly_name, options)

    # Single button to trigger prediction
    if st.button('Predict probability of warning ticket'):
        # 1-row DataFrame with same columns used during training
        X_example = pd.DataFrame([inputs])

        # Use predict_proba (not "precit")
        proba = clf.predict_proba(X_example)[0]  # e.g. [p(class 0), p(class 1)]

        # Your target: warning_binary = 1 if NOT citation, 0 if citation
        # Make this robust to class ordering:
        classes = list(clf.classes_)
        idx_citation = classes.index(0)
        idx_warning = classes.index(1)

        p_citation = proba[idx_citation]
        p_warning = proba[idx_warning]

        col_warning, col_citation = st.columns(2)

        #color code the text box based on which is more likely
        if p_warning > p_citation:
            box1_col= '#3D56A5'
            box2_col = '#868E96'
        else:
            box1_col= '#868E96'
            box2_col = '#E57A77'

        with col_warning:
            html_content = f"""
            <div style="background-color:{box1_col}; padding:30px; border-radius:15px; text-align:center; color:white; font-size:60px; font-weight:700;">
                Predicted Probability of a Warning: {p_warning:.0%}
            </div>
            """
            st.markdown(html_content, unsafe_allow_html=True)

        with col_citation:
            html_content = f"""
            <div style="background-color:{box2_col}; padding:30px; border-radius:15px; text-align:center; color:white; font-size:60px; font-weight:700;">
                Predicted Probability of a Citation: {p_citation:.0%}
            </div>
            """
            st.markdown(html_content, unsafe_allow_html=True)

else:
    st.info("Train a model above to explore predictions.")