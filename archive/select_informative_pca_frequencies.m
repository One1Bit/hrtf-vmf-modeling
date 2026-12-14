%% SELECT INFORMATIVE FREQUENCIES FROM SUBJECT-CENTERED PC1
% Source: results/vmf_subject_centered_pca/subject_centered_pca.mat
% Score: inter-subject variance of original (unstandardized) PC1 scores.
% Selection: highest variance with minimum frequency separation.
% Outputs: 10- and 20-bin selections aligned to the vMF dataset.
%
% NOTE: This is an EXPLORATORY selection using the subjects in the PCA file.
% For unbiased cross-validation, refit PCA and select frequencies using
% TRAINING SUBJECTS ONLY in each fold. Do not select from test subjects.

clear; close all; clc;

%% ===== SETTINGS =====
rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
pcaFile = fullfile(rootDir, 'results', 'vmf_subject_centered_pca', ...
    'subject_centered_pca.mat');
vmfFile = fullfile(rootDir, 'resultsbackups', 'vmf_fixed_K=1_full.mat');
outDir = fullfile(rootDir, 'results', 'pca_frequency_selection');

freqRangeHz = [2000 10000];
nSelected = [10 20];
minSpacingHz = 200; % Avoid choosing many adjacent, redundant FFT bins

%% ===== LOAD EXISTING DATA =====
P = load(pcaFile, 'pc1Scores', 'freqHz', 'subjects', 'ear', ...
    'featureMode', 'components');
V = load(vmfFile, 'frequencies', 'freqBins', 'subjectIDs', 'Nfft');

pc1Scores = double(P.pc1Scores);    % subjects x frequencies
pcaFreqHz = double(P.freqHz(:));
vmfFreqHz = double(V.frequencies(:));
vmfFreqBins = V.freqBins(:);

assert(size(pc1Scores,1) == numel(P.subjects), ...
    'PCA subject dimension mismatch.');
assert(size(pc1Scores,2) == numel(pcaFreqHz), ...
    'PCA frequency dimension mismatch.');
assert(all(isfinite(pc1Scores(:))), 'Nonfinite PCA scores.');
assert(all(diff(pcaFreqHz) > 0) && all(diff(vmfFreqHz) > 0), ...
    'Frequency vectors must be increasing.');
assert(all(ismember(P.subjects(:), V.subjectIDs(:))), ...
    'PCA and vMF subject lists are incompatible.');

%% ===== RANK FREQUENCIES BY BETWEEN-SUBJECT PC1 VARIANCE =====
% No frequency-wise standardization: it would suppress variance ranking.
pc1Variance = var(pc1Scores, 0, 1).';

% Only use frequencies available in the vMF dataset and the chosen range.
candidatePcaIdx = find(pcaFreqHz >= freqRangeHz(1) & ...
    pcaFreqHz <= freqRangeHz(2));

% Find corresponding vMF bins and reject mismatches.
vmfStepHz = median(diff(vmfFreqHz));
matchTolHz = vmfStepHz/2 + 1e-6;

candidateVmfIdx = zeros(numel(candidatePcaIdx),1);
valid = false(numel(candidatePcaIdx),1);
for k = 1:numel(candidatePcaIdx)
    [distanceHz, idx] = min(abs(vmfFreqHz - pcaFreqHz(candidatePcaIdx(k))));
    if distanceHz <= matchTolHz
        candidateVmfIdx(k) = idx;
        valid(k) = true;
    end
end

candidatePcaIdx = candidatePcaIdx(valid);
candidateVmfIdx = candidateVmfIdx(valid);
assert(~isempty(candidatePcaIdx), 'No matching PCA / vMF frequencies.');

% Keep at most one candidate per vMF bin.
[~, keep] = unique(candidateVmfIdx, 'stable');
candidatePcaIdx = candidatePcaIdx(keep);
candidateVmfIdx = candidateVmfIdx(keep);

[~, priority] = sort(pc1Variance(candidatePcaIdx), 'descend');
rankedPcaIdx = candidatePcaIdx(priority);
rankedVmfIdx = candidateVmfIdx(priority);

%% ===== GREEDY SELECTION WITH MINIMUM SPACING =====
maxCount = max(nSelected);
chosenPcaIdx = zeros(maxCount,1);
chosenVmfIdx = zeros(maxCount,1);
nChosen = 0;

for k = 1:numel(rankedPcaIdx)
    f = vmfFreqHz(rankedVmfIdx(k));
    if nChosen == 0 || all(abs(f - vmfFreqHz(chosenVmfIdx(1:nChosen))) >= minSpacingHz)
        nChosen = nChosen + 1;
        chosenPcaIdx(nChosen) = rankedPcaIdx(k);
        chosenVmfIdx(nChosen) = rankedVmfIdx(k);
        if nChosen == maxCount
            break;
        end
    end
end

assert(nChosen == maxCount, ...
    'Not enough separated frequencies. Reduce minSpacingHz.');

%% ===== SAVE FREQUENCY SETS =====
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

selection = struct();
selection.sourceFile = pcaFile;
selection.pcaEar = P.ear; % Selection originates from this PCA ear
selection.featureMode = P.featureMode;
selection.components = P.components;
selection.subjectIDs = P.subjects(:);
selection.freqRangeHz = freqRangeHz;
selection.minSpacingHz = minSpacingHz;
selection.pcaFreqHz = pcaFreqHz;
selection.pc1Variance = pc1Variance;

for count = nSelected
    % Rank-order is useful for nesting: top 10 is contained in top 20.
    idxPCA = chosenPcaIdx(1:count);
    idxVMF = chosenVmfIdx(1:count);

    % Sort into frequency order for the neural network input vector.
    [frequencyHz, order] = sort(vmfFreqHz(idxVMF));
    idxPCA = idxPCA(order);
    idxVMF = idxVMF(order);

    field = sprintf('top%d', count);
    selection.(field).frequencyHz = frequencyHz(:);
    selection.(field).pcaIndices = idxPCA(:);
    selection.(field).vmfIndices = idxVMF(:);
    selection.(field).fftBins = vmfFreqBins(idxVMF(:));
    selection.(field).pc1Variance = pc1Variance(idxPCA(:));

    resultTable = table(frequencyHz(:), idxVMF(:), ...
        vmfFreqBins(idxVMF(:)), pc1Variance(idxPCA(:)), ...
        'VariableNames', {'Frequency_Hz','VMF_Index','FFT_Bin', ...
        'PC1_Variance'});

    fprintf('\nTop %d frequencies (ascending Hz):\n', count);
    disp(resultTable);
    writetable(resultTable, fullfile(outDir, sprintf('top%d_frequencies.csv',count)));
end

save(fullfile(outDir, 'selected_pca_frequencies.mat'), 'selection');

%% ===== ONE DIAGNOSTIC PLOT =====
figure('Color','w', 'Name','PC1 variance and selected frequencies');
plot(pcaFreqHz(candidatePcaIdx), pc1Variance(candidatePcaIdx), ...
    'Color',[0.25 0.25 0.25], 'LineWidth',1.2);
hold on;

f20 = selection.top20.frequencyHz;
v20 = selection.top20.pc1Variance;
plot(f20, v20, 'o', 'MarkerSize',6, ...
    'MarkerFaceColor',[0.9 0.6 0.2], 'MarkerEdgeColor','none');

f10 = selection.top10.frequencyHz;
v10 = selection.top10.pc1Variance;
plot(f10, v10, 'o', 'MarkerSize',7, ...
    'MarkerFaceColor',[0.15 0.45 0.85], 'MarkerEdgeColor','none');

grid on;
xlabel('Frequency (Hz)');
ylabel('Between-subject PC1 variance');
title(sprintf('Informative bands | PCA ear %d | minimum gap %g Hz', ...
    P.ear, minSpacingHz));
legend('PC1 variance', 'Top 20', 'Top 10', 'Location','best');
xlim(freqRangeHz);

fprintf('\nSaved selections in: %s\n', outDir);
