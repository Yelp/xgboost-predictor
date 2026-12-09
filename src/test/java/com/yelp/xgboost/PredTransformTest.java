/*
 * Copyright 2026 Yelp Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.yelp.xgboost;

import static com.yelp.xgboost.testing.BoosterTestUtils.NUM_FEATURES;
import static org.junit.Assert.assertArrayEquals;

import com.yelp.xgboost.testing.BoosterTestUtils;
import ml.dmlc.xgboost4j.java.Booster;
import org.junit.Test;

/**
 * {@link Predictor#predTransform(float[])} turns one {@code predictRaw} result into what {@code
 * predict} returns, so a caller can get both outputs from a single pass over the trees.
 */
public class PredTransformTest {

  @Test
  public void matchesPredictForBinaryLogistic() throws Exception {
    assertMatchesPredict(BoosterTestUtils.trainBinaryBooster(BoosterTestUtils.binomialDataset()));
  }

  @Test
  public void matchesPredictForMultiSoftprob() throws Exception {
    assertMatchesPredict(
        BoosterTestUtils.trainMultinomialBooster(BoosterTestUtils.multinomialDataset()));
  }

  @Test
  public void matchesPredictForMultiSoftmax() throws Exception {
    assertMatchesPredict(
        BoosterTestUtils.trainMultinomialSoftmaxBooster(BoosterTestUtils.multinomialDataset()));
  }

  @Test
  public void matchesPredictForGamma() throws Exception {
    assertMatchesPredict(BoosterTestUtils.trainGammaBooster(BoosterTestUtils.binomialDataset()));
  }

  @Test
  public void leavesItsInputUnchanged() throws Exception {
    Predictor predictor =
        BoosterTestUtils.predictorFromBooster(
            BoosterTestUtils.trainMultinomialBooster(BoosterTestUtils.multinomialDataset()));
    float[] raw = predictor.predictRaw(row(), 0);
    float[] before = raw.clone();
    predictor.predTransform(raw);
    assertArrayEquals(before, raw, 0.0f);
  }

  private static void assertMatchesPredict(Booster booster) throws Exception {
    Predictor predictor = BoosterTestUtils.predictorFromBooster(booster);
    FVec feat = row();
    assertArrayEquals(
        predictor.predict(feat, 0), predictor.predTransform(predictor.predictRaw(feat, 0)), 0.0f);
  }

  private static FVec row() {
    float[] values = new float[NUM_FEATURES];
    for (int j = 0; j < NUM_FEATURES; j++) {
      values[j] = (j + 1) / (float) (NUM_FEATURES + 1);
    }
    return FVec.fromArray(values);
  }
}
