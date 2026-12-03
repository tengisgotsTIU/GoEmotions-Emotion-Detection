# GoEmotions-Emotion-Detection
Multi-label emotion detection using GoEmotions and a pre-trained RoBERTa model.

# Multi-Label Emotion Detection with GoEmotions

## Project Overview

The goal of this project is to identify human emotions in English text using a pre-trained AI model. Unlike traditional sentiment analysis, which usually classifies text as positive, negative or neutral, our model can detect multiple emotions in a single sentence.

We used the GoEmotions dataset and a pre-trained RoBERTa model from Hugging Face. The project was implemented in Python using Google Colab without additional training or fine-tuning.

## Dataset

We used the GoEmotions dataset developed by Google Research. It contains English Reddit comments labeled with 27 different emotions and neutral.

- Total comments: 54,263
- Training set: 43,410
- Validation set: 5,426
- Test set: 5,427
- Number of labels: 28

The training set was used for exploratory data analysis, while the test set was used to evaluate the model. The validation set was not used because we did not perform fine-tuning or threshold optimization.

Dataset: [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions)

## Model

We used the SamLowe RoBERTa model, which was already fine-tuned on the GoEmotions dataset.

The model generates a score for each of the 28 emotion labels. We use a sigmoid function to convert these scores into values between 0 and 1. Emotions with a score of 0.5 or higher are selected as predictions.

Model: [SamLowe/roberta-base-go_emotions](https://huggingface.co/SamLowe/roberta-base-go_emotions)

## Methodology

1. Load and inspect the GoEmotions dataset.
2. Check for missing values, invalid labels and duplicate comments.
3. Convert emotion labels into binary vectors.
4. Perform exploratory data analysis.
5. Load the pre-trained model and tokenizer.
6. Generate predictions for the test dataset.
7. Evaluate the model using classification metrics.
8. Analyze representative predictions and errors.
9. Test the model using custom text inputs.

## Exploratory Data Analysis

We created four visualizations throughout the project:

- Emotion label frequency
- Comment length distribution
- Number of emotion labels per comment
- F1-score for each emotion

Our main findings were:

- Neutral was the most common label with 14,219 training comments, while grief was the least common with only 77.
- The median comment length was 12 words.
- Around 16.4% of training comments contained multiple emotion labels.

## Evaluation Results

The model was evaluated using all 5,427 comments from the official test set.

| Metric | Result |
|---|---:|
| Exact Match Accuracy | 47.47% |
| Micro Precision | 68.48% |
| Micro Recall | 51.15% |
| Micro F1-score | 58.56% |
| Macro Precision | 57.55% |
| Macro Recall | 39.63% |
| Macro F1-score | 45.04% |
| No Prediction Rate | 17.30% |

The model performed particularly well at identifying gratitude, amusement and love. However, it struggled with less common emotions such as grief, pride and relief.

## Example Prediction

Input:

"I finally passed my exam, but I'm nervous about the next one."

Model output:

| Emotion | Score |
|---|---:|
| Nervousness | 60.04% |
| Fear | 17.47% |
| Joy | 11.79% |
| Excitement | 9.07% |
| Caring | 7.99% |

Detected emotion: Nervousness

Only nervousness reached the prediction threshold of 0.5.

## Libraries Used

- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

The library versions used in our experiment are listed in requirements.txt.

## How to Run

1. Download the notebook from the notebook folder.
2. Open Google Colab at https://colab.research.google.com/.
3. Upload GoEmotions_Final_Project.ipynb.
4. Go to Runtime > Change runtime type.
5. Select a GPU runtime (recommended).
6. Select Runtime > Run all.

The notebook automatically installs the required libraries and downloads the dataset and model. No manual dataset download or API key is required.

To test your own sentence, change the input text in Section 8 and run the cell.

The evaluation results and figures are automatically saved in the results folder.

## Limitations

The dataset is imbalanced, meaning some emotions appear much more frequently than others. This may contribute to the model's poor performance on rare emotions.

The model also struggles with ambiguous sentences, overlapping emotions and limited context. Around 17.3% of test comments did not receive any emotion prediction.

We found 32 identical comment texts appearing in both the training and test sets. We retained the original dataset splits, but this overlap may affect the evaluation results.

Since the dataset consists of Reddit comments, the model may perform differently on other types of text.

## Technical Difficulties

During installation, we encountered a dependency conflict involving the huggingface-hub library and other pre-installed Google Colab libraries. However, this did not prevent the notebook from running successfully.

## Conclusion

We successfully built and evaluated a multi-label emotion detection application using a pre-trained AI model.

Although the model performed well at identifying certain emotions, it still struggled with rare emotions and sentences with unclear meanings. Through this project, we learned how data distribution, context and evaluation methods can affect the performance of an AI model.

## Use of AI Assistance

ChatGPT was used to assist with project planning, Python code development, debugging, understanding evaluation metrics and organizing the project documentation.

The notebook was executed in Google Colab, and the reported evaluation results were obtained from the actual model predictions.

## References

- [GoEmotions Dataset](https://huggingface.co/datasets/google-research-datasets/go_emotions)
- [Pre-trained RoBERTa Model](https://huggingface.co/SamLowe/roberta-base-go_emotions)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
