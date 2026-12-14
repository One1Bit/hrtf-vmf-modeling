
%% CLUSTER SUBJECTS BY SUBJECT-CENTERED PC1 vs FREQUENCY
% Uses previously computed PCA scores.
% Supports logarithmic, linear and all-frequency sampling.
% No PCA refitting or vMF reconstruction.

clear; close all; clc;

%% ================= SETTINGS =================

inputFile = fullfile('results', ...
    'vmf_subject_centered_pca','subject_centered_pca.mat');

outBaseDir = fullfile('results','vmf_pc1_curve_clustering');

% Frequency selection
frequencyRangeHz = [200 16000];
frequencySampling = 'all';      % 'log', 'linear', 'all'
nFrequencyPoints = 64;         % Ignored for 'all'

% Clustering
distanceMetric = 'correlation'; % 'correlation', 'euclidean', 'cosine'
linkageMethod = 'complete';     % 'average', 'complete', 'single'

standardizeByFreq = false;

KtoTest = 6:12;
clusterK = 0;                   % 0 = automatic silhouette selection
minClusterSize = 3;

% Figures
plotFrequencyScale = 'linear';     % 'log' or 'linear'
showNormalizedCurves = true;
showPC1Loadings = true;

% ================= LOAD PCA =================

P = load(inputFile, ...
    'pc1Scores','freqHz','subjects', ...
    'featureMode','components','pc1Weights','ear');

subjects = P.subjects(:);
freqHz = double(P.freqHz(:));
pc1Scores = double(P.pc1Scores);

pcaFeatureMode = P.featureMode;
pcaComponents = P.components;

[n,F] = size(pc1Scores);

assert(numel(subjects)==n && numel(freqHz)==F);
assert(all(isfinite(pc1Scores(:))));
assert(all(diff(freqHz)>0));

% ================= SELECT FREQUENCIES =================

lowHz = max(frequencyRangeHz(1),freqHz(1));
highHz = min(frequencyRangeHz(2),freqHz(end));

assert(lowHz>0 && lowHz<highHz);

switch lower(frequencySampling)

    case 'log'
        targetHz = logspace( ...
            log10(lowHz),log10(highHz),nFrequencyPoints);

        [~,idx] = min(abs( ...
            bsxfun(@minus,freqHz,targetHz)),[],1);

        selectedColumns = unique(idx,'stable');

    case 'linear'
        targetHz = linspace( ...
            lowHz,highHz,nFrequencyPoints);

        [~,idx] = min(abs( ...
            bsxfun(@minus,freqHz,targetHz)),[],1);

        selectedColumns = unique(idx,'stable');

    case 'all'
        selectedColumns = find( ...
            freqHz>=lowHz & freqHz<=highHz).';

    otherwise
        error('Unknown frequencySampling mode.');

end

selectedColumns = selectedColumns(:).';
selectedFreqHz = freqHz(selectedColumns);

% Matrix: subjects x selected frequencies
referencePC1 = pc1Scores(:,selectedColumns);
curveFeatures = referencePC1;

fprintf('\nSampling: %s\n',frequencySampling);
fprintf('Selected frequencies: %d\n',numel(selectedColumns));
fprintf('Frequency range: %.1f - %.1f Hz\n', ...
    selectedFreqHz(1),selectedFreqHz(end));

% ================= STANDARDIZATION =================

if standardizeByFreq
    sd = std(curveFeatures,0,1);
    sd = max(sd,max(1e-8,1e-3*max(sd)));

    curveFeatures = bsxfun(@rdivide,curveFeatures,sd);
end

% Correlation requires nonconstant subject curves
if strcmpi(distanceMetric,'correlation')
    assert(all(std(curveFeatures,0,2)>1e-12), ...
        'Some subject curves are nearly constant.');
end

% ================= DISTANCES =================

pairDistances = pdist(curveFeatures,distanceMetric);

assert(all(isfinite(pairDistances)));

distanceMatrix = squareform(pairDistances);

% Hierarchical clustering tree
Z = linkage(pairDistances,linkageMethod);

% ================= SILHOUETTE SWEEP =================

meanSilhouette = nan(numel(KtoTest),1);
minimumClusterSize = nan(numel(KtoTest),1);
actualK = zeros(numel(KtoTest),1);

for t = 1:numel(KtoTest)

    groups = cluster(Z,'maxclust',KtoTest(t));

    ids = unique(groups);
    actualK(t) = numel(ids);

    minimumClusterSize(t) = min( ...
        arrayfun(@(c)sum(groups==c),ids));

    if actualK(t)>=2
        sv = silhouetteFromDistances(distanceMatrix,groups);
        meanSilhouette(t) = mean(sv);
    end
end

% ================= SELECT K =================

if clusterK==0

    allowed = isfinite(meanSilhouette) & ...
        minimumClusterSize>=minClusterSize;

    if ~any(allowed)
        warning('No K satisfies minimum cluster size.');
        allowed = isfinite(meanSilhouette);
    end

    assert(any(allowed),'No valid clustering found.');

    scores = meanSilhouette;
    scores(~allowed) = -Inf;

    [~,ix] = max(scores);
    chosenK = KtoTest(ix);

else
    chosenK = clusterK;
end

clusterIDs = cluster(Z,'maxclust',chosenK);
[~,~,clusterIDs] = unique(clusterIDs);

chosenK = numel(unique(clusterIDs));

clusterSizes = accumarray(clusterIDs,1,[chosenK,1]);

pointSilhouette = silhouetteFromDistances( ...
    distanceMatrix,clusterIDs);

selectedMeanSilhouette = mean(pointSilhouette);

fprintf('\nSelected K: %d\n',chosenK);
fprintf('Mean silhouette: %.3f\n',selectedMeanSilhouette);
fprintf('Cluster sizes: %s\n',mat2str(clusterSizes.'));

% ================= FIGURE 1: SILHOUETTE =================

figure('Color','w','Name','Silhouette vs K');

plot(KtoTest,meanSilhouette,'-o', ...
    'LineWidth',1.5,'MarkerSize',7);

hold on;

plot(chosenK,selectedMeanSilhouette,'rp', ...
    'MarkerFaceColor','r','MarkerSize',12);

grid on;
xlabel('Number of clusters K');
ylabel('Mean silhouette');

title(sprintf('%s sampling | %s distance | %s linkage', ...
    frequencySampling,distanceMetric,linkageMethod));

% ================= FIGURE 2: DENDROGRAM =================

figure('Color','w','Name','Dendrogram', ...
    'Position',[100 80 1300 650]);

[~,~,leafOrder] = dendrogram(Z,0, ...
    'Labels',cellstr(string(subjects)));

xlabel('Subject ID');
ylabel('Linkage distance');

title(sprintf('Hierarchical clustering | K = %d',chosenK));

set(gca,'XTickLabelRotation',90,'FontSize',8);
grid on;

% ================= FIGURE 3: DISTANCE MATRIX =================

figure('Color','w','Name','Distance matrix', ...
    'Position',[120 70 980 820]);

imagesc(distanceMatrix(leafOrder,leafOrder));
axis image;
colorbar;
hold on;

orderedLabels = clusterIDs(leafOrder);

boundaries = find(diff(orderedLabels)~=0)+0.5;

for boundary = boundaries(:).'
    xline(boundary,'w-','LineWidth',1.2);
    yline(boundary,'w-','LineWidth',1.2);
end

ticks = unique([1:8:n,n]);

set(gca, ...
    'XTick',ticks,'YTick',ticks, ...
    'XTickLabel',string(subjects(leafOrder(ticks))), ...
    'YTickLabel',string(subjects(leafOrder(ticks))), ...
    'XTickLabelRotation',90);

xlabel('Subject ID');
ylabel('Subject ID');

title(sprintf('Pairwise %s distances',distanceMetric));

% ================= FIGURE 4: ORIGINAL PC1 CURVES =================

mask = freqHz>=lowHz & freqHz<=highHz;

figure('Color','w','Name','Original PC1 cluster means');
hold on;

plot(freqHz(mask),pc1Scores(:,mask).', ...
    'Color',[0.85 0.85 0.85], ...
    'LineWidth',0.4,'HandleVisibility','off');

colors = lines(chosenK);
handles = gobjects(chosenK,1);
labels = cell(chosenK,1);

for c=1:chosenK
    members = clusterIDs==c;

    avg = mean(pc1Scores(members,mask),1);

    handles(c) = plot(freqHz(mask),avg, ...
        'Color',colors(c,:),'LineWidth',2);

    labels{c} = sprintf('Cluster %d (n=%d)', ...
        c,sum(members));
end

set(gca,'XScale',plotFrequencyScale);

xlabel('Frequency (Hz)');
ylabel('Subject-centered PC1 score');
title('Mean original PC1 curves by cluster');

legend(handles,labels,'Location','best');
grid on;

% ================= FIGURE 5: NORMALIZED CURVES =================

if showNormalizedCurves

    % Normalize each subject across selected frequencies.
    % For correlation distance, this shows the shape
    % used by the clustering metric.

    mu = mean(referencePC1,2);
    sd = std(referencePC1,0,2);

    normalizedScores = bsxfun(@rdivide, ...
        bsxfun(@minus,pc1Scores,mu),max(sd,eps));

    figure('Color','w','Name','Normalized PC1 curves');
    hold on;

    normHandles = gobjects(chosenK,1);

    for c=1:chosenK
        members = clusterIDs==c;

        avg = mean(normalizedScores(members,mask),1);

        normHandles(c) = plot(freqHz(mask),avg, ...
            'Color',colors(c,:),'LineWidth',2);
    end

    set(gca,'XScale',plotFrequencyScale);

    xlabel('Frequency (Hz)');
    ylabel('Normalized PC1 score');
    title('Mean normalized PC1 shape by cluster');

    legend(normHandles,labels,'Location','best');
    grid on;
end

% ================= FIGURE 6: PC1 SPATIAL LOADINGS =================

if showPC1Loadings

    w = double(P.pc1Weights(:));
    uniformDirection = ones(numel(w),1)/sqrt(numel(w));

    alignment = abs(dot(w,uniformDirection));

    fprintf('Alignment with uniform spatial gain: %.3f\n', ...
        alignment);

    figure('Color','w','Name','PC1 spatial loadings');

    plot(w,'-o');
    grid on;

    xlabel('Spatial direction index');
    ylabel('PC1 weight');
    title('Fixed PC1 spatial loadings');
end

% ================= CLUSTER DISTANCES =================

clusterMeanDistances = nan(chosenK,chosenK);

for c1=1:chosenK
    i1 = find(clusterIDs==c1);

    for c2=1:chosenK
        i2 = find(clusterIDs==c2);

        block = distanceMatrix(i1,i2);

        if c1==c2
            block = block(triu(true(size(block)),1));
        end

        if ~isempty(block)
            clusterMeanDistances(c1,c2) = mean(block(:));
        end
    end
end

% ================= OUTPUT DIRECTORY =================

% Each configuration is stored separately.

if clusterK==0
    kTag = 'autoK';
else
    kTag = sprintf('K%d',clusterK);
end

runName = sprintf( ...
    '%s_ear%d_%s_%s_%s_%dto%d_N%d_std%d_%s', ...
    pcaFeatureMode,P.ear,frequencySampling, ...
    distanceMetric,linkageMethod, ...
    round(lowHz),round(highHz), ...
    numel(selectedColumns),standardizeByFreq,kTag);

outDir = fullfile(outBaseDir,runName);

if ~exist(outDir,'dir')
    mkdir(outDir);
end

% ================= SAVE =================

sweepTable = table( ...
    KtoTest(:),actualK,meanSilhouette,minimumClusterSize, ...
    'VariableNames', ...
    {'RequestedK','ActualK','MeanSilhouette', ...
     'MinimumClusterSize'});

subjectTable = table( ...
    subjects,clusterIDs,pointSilhouette, ...
    'VariableNames', ...
    {'SubjectID','Cluster','Silhouette'});

writetable(sweepTable, ...
    fullfile(outDir,'silhouette_K_sweep.csv'));

writetable(subjectTable, ...
    fullfile(outDir,'subject_clusters.csv'));

writematrix(clusterMeanDistances, ...
    fullfile(outDir,'cluster_mean_distances.csv'));

save(fullfile(outDir,'pc1_clustering_results.mat'), ...
    'subjects','freqHz','pc1Scores', ...
    'selectedFreqHz','selectedColumns', ...
    'referencePC1','curveFeatures', ...
    'distanceMatrix','Z','leafOrder', ...
    'clusterIDs','pointSilhouette', ...
    'meanSilhouette','KtoTest','clusterSizes', ...
    'chosenK','clusterMeanDistances', ...
    'distanceMetric','linkageMethod', ...
    'frequencyRangeHz','frequencySampling', ...
    'nFrequencyPoints','standardizeByFreq', ...
    'pcaFeatureMode','pcaComponents');

fprintf('\nResults saved in:\n%s\n',outDir);

%% ================= LOCAL FUNCTION =================

function s = silhouetteFromDistances(D,labels)

    labels = labels(:);
    n = numel(labels);
    s = zeros(n,1);

    ids = unique(labels);

    if numel(ids)<2
        return;
    end

    for i=1:n

        same = find(labels==labels(i));
        same(same==i) = [];

        if isempty(same)
            continue;
        end

        a = mean(D(i,same));

        b = Inf;

        for c=ids(:).'
            if c==labels(i)
                continue;
            end

            b = min(b,mean(D(i,labels==c)));
        end

        s(i) = (b-a)/max([a,b,eps]);
    end
end
