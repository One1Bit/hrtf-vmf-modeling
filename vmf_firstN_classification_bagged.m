%% Subject identification from the first N vMF components, N = 1:10
% Existing K=10 fits -> 64 fixed directions -> Bagged Trees classification.
% Same held-out frequencies, subjects, and classifier for every N.
% Requires fibonacci_sphere.m and Statistics and Machine Learning Toolbox.
clear; close all; clc;
rng(42);

%% SETTINGS
modelFile = fullfile('resultsbackups','vmf_fixed_K=10_full.mat');
outputDir = fullfile('results','vmf_firstN_classification');
ear = 1;                  % 1 = left, 2 = right
freqStride = 1;           % 8 = fast (~256 bins); 1 = all 2048 bins (much slower)
testEvery = 5;            % every fifth selected frequency is held out
includeFrequency = true;  % 64 directions + FrequencyHz predictor
numTrees = 50;
minLeafSize = 10;
maxNumSplits = 500;
saveDatasets = true;      % one Train_selected / Test_selected .mat file per N
saveModels = false;       % set true to retain trained classifier objects

%% LOAD EXISTING K=10 MODELS AND PROJECT TO A COMMON GRID
D = load(modelFile,'allModels','subjectIDs','frequencies','dirs');


[dirs64,~,~] = fibonacci_sphere(64);
subjectIDs = D.subjectIDs(:);
usedFreq = 1:freqStride:numel(D.frequencies);
freqHz = D.frequencies(usedFreq);
nSubjects = numel(subjectIDs);
nFreq = numel(usedFreq);
K = numel(D.allModels{1,usedFreq(1),ear}.pi);
nRows = nSubjects*nFreq;

% X(subject-frequency observation, spatial direction, number of components)
X = zeros(nRows,64,K,'single');
for s = 1:nSubjects
    for q = 1:nFreq
        m = D.allModels{s,usedFreq(q),ear};
        [~,idx] = sort(m.pi(:),'descend');
        m.pi = m.pi(idx);
        m.kappa = m.kappa(idx);
        m.mu = m.mu(idx,:);

        % Exactly the normalization used in the previous first-N dataset:
        % full K-component mass on the ORIGINAL grid fixes the scale.
        Vfit = componentValues(D.dirs,m);
        V64 = componentValues(dirs64,m);
        C = double(m.scale) * V64 / sum(Vfit(:));  % 64 x K
        X((s-1)*nFreq+q,:,:) = reshape(single(cumsum(C,2)),1,64,K);
    end
    if mod(s,8)==0 || s==nSubjects
        fprintf('Reconstructed %d/%d subjects\n',s,nSubjects);
    end
end

%% ONE FREQUENCY-HELD-OUT SPLIT, IDENTICAL FOR ALL N
isTestFreq = false(nFreq,1);
isTestFreq(testEvery:testEvery:end) = true;
isTest = repmat(isTestFreq,nSubjects,1);
isTrain = ~isTest;
rowSubjectIDs = repelem(subjectIDs,nFreq);
rowFrequencyHz = repmat(freqHz(:),nSubjects,1);
Y = categorical(rowSubjectIDs);

if ~isfolder(outputDir), mkdir(outputDir); end
featureNames = cellstr(compose('Dir%02d',1:64));
results = zeros(K,4);

fprintf('\nSubjects: %d | bins: %d | train: %d | test: %d | classes: %d\n', ...
    nSubjects,nFreq,nnz(isTrain),nnz(isTest),nSubjects);
fprintf('Classifier: Bagged Trees (%d trees, min leaf %d, max splits %d)\n\n', ...
    numTrees,minLeafSize,maxNumSplits);

%% TRAIN AND EVALUATE N = 1, 2, ... K
for N = 1:K
    Xi = X(:,:,N);
    Train_selected = array2table(Xi(isTrain,:),'VariableNames',featureNames);
    Test_selected = array2table(Xi(isTest,:),'VariableNames',featureNames);
    if includeFrequency
        Train_selected.FrequencyHz = rowFrequencyHz(isTrain);
        Test_selected.FrequencyHz = rowFrequencyHz(isTest);
    end
    Train_selected.SubjectID = Y(isTrain);
    Test_selected.SubjectID = Y(isTest);

    % Save precisely the datasets used by the automatic classifier.
    if saveDatasets
        save(fullfile(outputDir,sprintf('dataset_N%02d.mat',N)), ...
            'Train_selected','Test_selected','subjectIDs','freqHz', ...
            'isTestFreq','N','ear','includeFrequency','-v7.3');
    end

    % Train independently for each N, with identical hyperparameters.
    Xtrain = double(Train_selected{:,1:end-1});
    Xtest  = double(Test_selected{:,1:end-1});
    Ytrain = Train_selected.SubjectID;
    Ytest  = Test_selected.SubjectID;
    tree = templateTree('MinLeafSize',minLeafSize, ...
                        'MaxNumSplits',maxNumSplits);
    model = fitcensemble(Xtrain,Ytrain,'Method','Bag', ...
        'NumLearningCycles',numTrees,'Learners',tree);

    YtrainPred = predict(model,Xtrain);
    [Ypred,scores] = predict(model,Xtest);
    [~,order] = sort(scores,2,'descend');
    bestFive = model.ClassNames(order(:,1:min(5,numel(model.ClassNames))));

    results(N,:) = [N, 100*mean(YtrainPred==Ytrain), ...
        100*mean(Ypred==Ytest),100*mean(any(bestFive==Ytest,2))];
    fprintf('N=%2d | train=%6.2f%% | test=%6.2f%% | top-5=%6.2f%%\n', ...
        results(N,1),results(N,2),results(N,3),results(N,4));

    Ytrue = Ytest; %#ok<NASGU>
    save(fullfile(outputDir,sprintf('predictions_N%02d.mat',N)), ...
        'Ytrue','Ypred','subjectIDs','freqHz','isTestFreq','N');
    if saveModels
        save(fullfile(outputDir,sprintf('trainedModel_N%02d.mat',N)), ...
            'model','N','-v7.3');
    end
end

%% SUMMARY + GRAPH
resultsTable = array2table(results,'VariableNames', ...
    {'N','TrainAccuracyPct','TestAccuracyPct','Top5AccuracyPct'});
disp(resultsTable);
writetable(resultsTable,fullfile(outputDir,'classification_vs_N.csv'));
save(fullfile(outputDir,'classification_results.mat'), ...
    'resultsTable','subjectIDs','freqHz','isTestFreq','ear', ...
    'freqStride','testEvery','includeFrequency','numTrees', ...
    'minLeafSize','maxNumSplits');

figure('Color','w','Name','Subject identification versus vMF components');
plot(resultsTable.N,resultsTable.TrainAccuracyPct,'--o','LineWidth',1.3); hold on;
plot(resultsTable.N,resultsTable.TestAccuracyPct,'-o','LineWidth',2);
plot(resultsTable.N,resultsTable.Top5AccuracyPct,'-s','LineWidth',1.3);
yline(100/nSubjects,':','Random top-1');
grid on; xticks(1:K); xlabel('Number of first vMF components');
ylabel('Subject identification accuracy (%)');
title(sprintf('Bagged Trees | %d subjects | %d train / %d test frequencies | ear %d', ...
    nSubjects,nnz(~isTestFreq),nnz(isTestFreq),ear));
legend('Train top-1','Held-out frequencies: top-1', ...
    'Held-out frequencies: top-5','Chance top-1','Location','best');
saveas(gcf,fullfile(outputDir,'classification_vs_N.png'));

% Optional joint overview if the earlier reconstruction-error CSV exists.
errorFile = fullfile('results','vmf_firstN_reconstruction', ...
    'summary_by_component_count.csv');
if isfile(errorFile)
    R = readtable(errorFile);
    figure('Color','w','Name','Reconstruction vs identification');
    yyaxis left;
    plot(R.N,R.MeanErrorPct,'-o','LineWidth',1.5);
    ylabel('Mean reconstruction error (%)');
    yyaxis right;
    plot(resultsTable.N,resultsTable.TestAccuracyPct,'-o','LineWidth',1.5);
    ylabel('Held-out subject accuracy (%)');
    grid on; xticks(1:K);
    xlabel('Number of first vMF components');
    title('Reconstruction fidelity versus subject discrimination');
    legend('Reconstruction error','Subject accuracy','Location','best');
    saveas(gcf,fullfile(outputDir,'reconstruction_vs_classification.png'));
end
fprintf('\nSaved datasets, predictions and summary to: %s\n',outputDir);

%% WEIGHTED vMF COMPONENT VALUES (NO GRID-DEPENDENT RENORMALIZATION)
function V = componentValues(dirs,m)
    k = double(m.kappa(:).');
    w = double(m.pi(:).');
    logC = -log(4*pi)*ones(size(k));
    mid = k >= 1e-8 & k < 50;
    large = k >= 50;
    logC(mid) = log(k(mid))-log(4*pi)-log(sinh(k(mid)));
    logC(large) = log(k(large))-log(4*pi)-(k(large)-log(2));
    V = exp((double(dirs)*double(m.mu).').*k + ...
        log(max(w,realmin)) + logC);
end
