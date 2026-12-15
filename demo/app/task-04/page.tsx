import metrics from "@/data/task04_metrics.json";
import BarChart from "@/components/BarChart";
import MetricTable from "@/components/MetricTable";
import type { TaskMetrics } from "@/lib/types";

const data = metrics as unknown as TaskMetrics & {
  corpus?: { source: string; documents: number };
  examples?: {
    review: string;
    preprocessed: string;
    logistic: { label: string; probabilities: Record<string, number> };
    naive_bayes: { label: string; probabilities: Record<string, number> };
  }[];
  top_terms?: { term: string; coefficient: number }[];
};

export default function Task04Page() {
  return (
    <>
      <p className="section-label">Task 04 · Natural Language Processing</p>
      <h1>NLP Sentiment Classification</h1>
      <p className="lede">
        Reading the polarity of review text with TF-IDF features, comparing Multinomial
        Naive Bayes and Logistic Regression &mdash; and keeping negation alive through
        preprocessing.
      </p>

      <h2>Dataset and preprocessing</h2>
      <div className="grid">
        <div className="card">
          <h3>Corpus</h3>
          <p>
            {data.corpus?.source ?? "NLTK movie_reviews"} &mdash;{" "}
            {data.corpus?.documents ?? 2000} balanced positive/negative documents.
            The official 10-row starter file is kept but is far too small to train on.
          </p>
        </div>
        <div className="card">
          <h3>Text pipeline</h3>
          <p>
            HTML tag removal, entity unescape, URL removal, punctuation cleanup (keeping
            apostrophes), lowercasing, tokenisation, stop-word removal, and WordNet
            lemmatisation. Negation cues stay in the text so &quot;not good&quot; never
            collapses into &quot;good&quot;.
          </p>
        </div>
        <div className="card">
          <h3>Representation</h3>
          <p>
            TfidfVectorizer with max_features=5000 and unigrams+bigrams, fitted on training
            text only inside the pipeline, so the vocabulary can never see test documents.
          </p>
        </div>
      </div>

      <h2>Actual evaluation results</h2>
      <MetricTable
        caption="Held-out test set (400 reviews)"
        rows={data.models}
        columns={[
          { key: "model", label: "Model" },
          { key: "accuracy", label: "Accuracy" },
          { key: "precision", label: "Precision" },
          { key: "recall", label: "Recall" },
          { key: "f1", label: "F1" },
          { key: "roc_auc", label: "ROC-AUC" },
        ]}
        highlight={{ key: "f1", direction: "max" }}
      />
      <BarChart
        title="Task 04: F1 by model"
        caption="Held-out F1 for both classifiers. The gap is small relative to the test-set size."
        bars={data.models.map((m) => ({ label: m.model, value: m.f1 ?? 0 }))}
        maxValue={1}
      />

      <figure className="figure">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src="/figures/task04-confusion-matrices.png" alt="Confusion matrices for Multinomial Naive Bayes and Logistic Regression" style={{ width: "100%", height: "auto" }} />
        <figcaption>Confusion matrices on 400 held-out reviews (actual vs predicted).</figcaption>
      </figure>

      <h2>Text preprocessing and TF-IDF in one paragraph</h2>
      <p>
        Cleaning removes everything that is not language (markup, links, punctuation),
        normalising case so the same word is not counted twice. Tokenisation turns the
        string into units; stop-word removal discards high-frequency low-information words
        while protecting negation cues; lemmatisation maps inflections to a base form,
        shrinking the vocabulary. TF-IDF then weights each remaining term by how often it
        appears in a document (term frequency) and how rare it is across documents (inverse
        document frequency), so discriminative words such as &quot;masterpiece&quot; count
        far more than ubiquitous ones.
      </p>

      <h2>Sentiment prediction examples</h2>
      <p>Precomputed by the trained models &mdash; probabilities are model outputs, not calibrated confidence.</p>
      <div style={{ overflowX: "auto" }}>
        <table className="metrics">
          <caption className="section-label">Example reviews and both models&apos; outputs</caption>
          <thead>
            <tr>
              <th scope="col">review</th>
              <th scope="col">LR label</th>
              <th scope="col" className="num">LR P(pos)</th>
              <th scope="col">NB label</th>
              <th scope="col" className="num">NB P(pos)</th>
            </tr>
          </thead>
          <tbody>
            {(data.examples ?? []).map((example) => (
              <tr key={example.review}>
                <td style={{ whiteSpace: "normal", minWidth: "22rem" }}>{example.review}</td>
                <td>{example.logistic.label}</td>
                <td className="num">{example.logistic.probabilities.positive.toFixed(3)}</td>
                <td>{example.naive_bayes.label}</td>
                <td className="num">{example.naive_bayes.probabilities.positive.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="section-label">
        Watch the negation rows: &quot;not bad&quot; and &quot;not good&quot; receive opposite
        treatment because negation survives preprocessing.
      </p>

      <h2>Honest reading</h2>
      <div className="callout">
        Logistic Regression edges ahead here, but both models are strong and the difference
        is small on 400 test documents. The real limits are not the score: the corpus is
        movie reviews, the model is bag-of-words (word order beyond bigrams is lost), and
        sarcasm or long-range negation remain hard. Probabilities are uncalibrated.
      </div>
    </>
  );
}
