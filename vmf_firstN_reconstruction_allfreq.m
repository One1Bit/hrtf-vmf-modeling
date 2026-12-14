%% vMF K=10: reconstruction error using the first N components (N = 1:10)
% All subjects, all saved frequencies, one ear. No refitting or subset search.
% Requires SOFAload, fibonacci_sphere, real_sh_matrix on the MATLAB path.
clear; close all; clc;

%% SETTINGS
modelFile = fullfile('resultsbackups','vmf_fixed_K=10_full.mat');
dataDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/HUTUBS/HRIRs';
outputDir = fullfile('results','vmf_firstN_reconstruction');
ear = 1;                         % 1 = left, 2 = right
plotNs = [1 2 3 4 5 6 7 8 9 10];          % Curves shown in the frequency plot
plotSmoothBins = 1;             % 1 = raw data, >1 = moving average (plot only)

%% LOAD MODELS AND COMMON 64-DIRECTION GRID
D = load(modelFile,'allModels','subjectIDs','frequencies', ...
    'freqBins','dirs','Nfft','L');
%%
[dirs64,az64,el64] = fibonacci_sphere(64);
Y64 = real_sh_matrix(D.L,az64,el64);

subjectIDs = D.subjectIDs(:);
frequencies = D.frequencies(:);
fftBins = D.freqBins(:);
nSubjects = numel(subjectIDs);
nFreq = numel(frequencies);
K = numel(D.allModels{1,1,ear}.pi);  % K = 10 from the fitted models
N = 1:K;
plotNs = intersect(plotNs,N,'stable');

% errors(subject, frequency, N): relative L2 error on the 64-point grid.
errors = zeros(nSubjects,nFreq,K,'single');
previousPositions = [];
projector64 = [];
timer = tic;

%% MEASURED HRTF AND CUMULATIVE vMF RECONSTRUCTION
for s = 1:nSubjects
    sofa = SOFAload(fullfile(dataDir, ...
        sprintf('pp%d_HRIRs_measured.sofa',subjectIDs(s))));
    pos = sofa.SourcePosition(:,1:2);

    % Identical SH projection across subjects with identical measurement grids.
    if isempty(projector64) || ~isequal(pos,previousPositions)
        Ymeasured = real_sh_matrix(D.L,deg2rad(pos(:,1)),deg2rad(pos(:,2)));
        projector64 = Y64 * pinv(Ymeasured);
        previousPositions = pos;
    end

    h = squeeze(sofa.Data.IR(:,ear,:));
    H = fft(h,D.Nfft,2);
    measured64 = abs(projector64 * H(:,fftBins));  % 64 x all frequencies

    for q = 1:nFreq
        model = D.allModels{s,q,ear};

        % 'First N' means the N largest pi values in EACH fitted model.
        [~,order] = sort(model.pi(:),'descend');
        model.pi = model.pi(order);
        model.kappa = model.kappa(order);
        model.mu = model.mu(order,:);

        % Same scaling as the earlier 64-direction dataset:
        % normalization uses ALL 10 components on the ORIGINAL fitting grid.
        Vfit = componentValues(D.dirs,model);
        V64 = componentValues(dirs64,model);
        C = double(model.scale) * V64 / sum(Vfit(:)); % 64 x K

        % Column N contains the SUM of the first N components.
        reconstructed = cumsum(C,2);                 % 64 x K
        y = double(measured64(:,q));                 % 64 x 1
        residual = bsxfun(@minus,reconstructed,y);    % 64 x K
        errors(s,q,:) = reshape(single(sqrt(sum(residual.^2,1)) / max(norm(y),eps)),1,1,K);
    end

    fprintf('Subject %d (%d/%d), %.1f min elapsed\n', ...
        subjectIDs(s),s,nSubjects,toc(timer)/60);
end

%% SUMMARY: MEAN ERROR AND SUBJECT-TO-SUBJECT VARIATION
% Each subject contributes equally; each frequency also contributes equally.
subjectMean = squeeze(mean(double(errors),2)); % subjects x K
frequencyMean = squeeze(mean(double(errors),1)); % frequencies x K
meanError = mean(subjectMean,1);
medianError = median(subjectMean,1);
q25 = prctile(subjectMean,25,1);
q75 = prctile(subjectMean,75,1);

gain = [NaN, 100*(meanError(1:end-1)-meanError(2:end))];
summaryTable = table(N.',100*meanError.',100*medianError.', ...
    100*q25.',100*q75.',gain.', ...
    'VariableNames',{'N','MeanErrorPct','MedianSubjectErrorPct', ...
    'SubjectQ25Pct','SubjectQ75Pct','ImprovementPctPoints'});
disp(summaryTable);

%% FIGURE 1: RECONSTRUCTION ERROR VS NUMBER OF COMPONENTS
fig1 = figure('Color','w','Name','Reconstruction error vs component count');
fill([N fliplr(N)],100*[q25 fliplr(q75)], ...
    [.82 .88 .98],'EdgeColor','none','FaceAlpha',.65); hold on;
plot(N,100*meanError,'-o','LineWidth',2,'MarkerFaceColor','auto');
plot(N,100*medianError,'--','LineWidth',1.3);
grid on; xticks(N); xlim([.8 K+.2]);
xlabel('Number of first vMF components (ranked by pi)');
ylabel('Relative L2 reconstruction error (%)');
title(sprintf('All %d subjects and %d frequencies | ear %d',nSubjects,nFreq,ear));
legend('Subject 25–75% (averaged across frequencies)', ...
    'Mean across subjects and frequencies','Median subject','Location','northeast');

%% FIGURE 2: RECONSTRUCTION ERROR VS FREQUENCY
fig2 = figure('Color','w','Name','Reconstruction error vs frequency'); hold on;
positive = frequencies > 0;  % exclude DC from log frequency axis
for n = plotNs
    curve = 100*frequencyMean(:,n);
    if plotSmoothBins > 1
        curve = movmean(curve,plotSmoothBins);
    end
    semilogx(frequencies(positive),curve(positive),'LineWidth',1.4);
end
grid on;
xlabel('Frequency (Hz)');
ylabel('Mean relative L2 reconstruction error (%)');
title(sprintf('Mean across %d subjects | ear %d',nSubjects,ear));
legend(cellstr(compose('N = %d',plotNs)),'Location','best');

%% SAVE FOR REPORTING AND LATER COMPARISONS
if ~isfolder(outputDir), mkdir(outputDir); end
writetable(summaryTable,fullfile(outputDir,'summary_by_component_count.csv'));
frequencyTable = array2table(100*frequencyMean, ...
    'VariableNames',cellstr(compose('ErrorN%dPct',N)));
frequencyTable = addvars(frequencyTable,frequencies, ...
    'Before',1,'NewVariableNames','FrequencyHz');
writetable(frequencyTable,fullfile(outputDir,'error_by_frequency.csv'));
save(fullfile(outputDir,'firstN_reconstruction_results.mat'), ...
    'errors','summaryTable','frequencyTable','subjectIDs','frequencies', ...
    'ear','N','dirs64','subjectMean','frequencyMean');
exportgraphics(fig1.CurrentAxes, ...
    fullfile(outputDir,'error_vs_component_count.png'), ...
    'Resolution',200);

exportgraphics(fig2.CurrentAxes, ...
    fullfile(outputDir,'error_vs_frequency.png'), ...
    'Resolution',200);
fprintf('\nSaved results to: %s\n',outputDir);

%% WEIGHTED vMF COMPONENT VALUES (no grid-dependent renormalization)
function V = componentValues(dirs,model)
    k = double(model.kappa(:).');
    w = double(model.pi(:).');
    logC = -log(4*pi)*ones(size(k));
    mid = k >= 1e-8 & k < 50;
    large = k >= 50;
    logC(mid) = log(k(mid))-log(4*pi)-log(sinh(k(mid)));
    logC(large) = log(k(large))-log(4*pi)-(k(large)-log(2));
    V = exp((double(dirs)*double(model.mu).').*k + ...
        log(max(w,realmin)) + logC);
end
