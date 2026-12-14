% vMF-only -> fixed R64 PCA | M=8,16,32,64,128 | 6-fold held-out TEST.
% No neural networks, PCA fitting, vMF fitting, or saved output by default.
% For each ear/fold: 70 TRAIN subjects select frequencies (if necessary),
% 10 VAL subjects select lambda, 16 TEST subjects evaluate the frozen method.
%
% Frequency sets are NESTED: M8 subset M16 subset M32 subset M64 subset M128.
% If five saved selections exist, they are loaded directly. Otherwise
% the fallback selector uses TRAIN-only PC1, preserving saved anchors.
% Prefer running hrtf_select_frequencies.m first to build all five sets.
% R64 high modes 33:64 receive the same 20x penalty as previous experiment.
% Magnitude is LINEAR (64 directions x 2049 FFT bins); NMSE is per subject.

clear; clc;

% Settings
cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.folds = 1:6;
cfg.ears = 1:2;
cfg.rangeHz = [2000 10000];
cfg.Mlist = [8 16 32 64 128];
cfg.lambdas = [0 0.01 0.03 0.1 0.3 1 3 10 30 100 300 1000];
cfg.r64ExtraPenalty = 20;
cfg.preferredSpacingHz = 200;
cfg.saveGeneratedSelections = false;  % No files written by default.
cfg.makePlot = false;                % No figures by default.

cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
cfg.vmfFile = fullfile(cfg.rootDir,'resultsbackups','vmf_fixed_K=10_full.mat');
cfg.selectionDir = fullfile(cfg.rootDir,'results','vmf_fixed_frequency');

assert(isequal(cfg.Mlist,[8 16 32 64 128]) && ...
    all(ismember(cfg.folds,1:6)) && numel(unique(cfg.folds))==numel(cfg.folds) && ...
    all(ismember(cfg.ears,1:2)) && numel(unique(cfg.ears))==numel(cfg.ears) && ...
    cfg.r64ExtraPenalty>=1 && cfg.preferredSpacingHz>0 && ...
    all(isfinite(cfg.lambdas(:))) && all(cfg.lambdas(:)>=0) && ...
    any(cfg.lambdas==0),'Invalid settings.');
assert(isfile(cfg.vmfFile) && isfolder(cfg.dataDir), ...
    'Missing vMF MAT or HUTUBS SOFA directory.');
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0 && ...
    exist('fibonacci_sphere','file')~=0, ...
    'Add SOFAload, real_sh_matrix, fibonacci_sphere to MATLAB path.');

% Preflight: only R64 PCA files are necessary (NOT encoder checkpoints).
missing = {};
for ear=cfg.ears
    for fold=cfg.folds
        f = pcaPath(cfg,fold,ear);
        if ~isfile(f), missing{end+1}=f; end %#ok<SAGROW>
    end
end
if ~isempty(missing)
    fprintf('Missing R64 PCA basis files (%d):\n',numel(missing));
    for i=1:numel(missing),fprintf('  %s\n',missing{i});end
    error('All requested R64 PCA bases are required. No TEST was opened.');
end

D = load(cfg.vmfFile,'allModels','subjectIDs','frequencies','freqBins','dirs');
subjectIDs = double(D.subjectIDs(:));
fitDirs = double(D.dirs);
assert(numel(subjectIDs)==96 && isequal(size(D.allModels),[96 2048 2]) && ...
    isequal(size(fitDirs,2),3) && numel(D.frequencies)==2048, ...
    'Unexpected vMF dataset structure.');
assert(isequal(double(D.freqBins(:)),(2:2049).'), ...
    'Expected vMF frequency indices to match FFT bins 2:2049.');
[dirs64,az64,el64] = fibonacci_sphere(64);
Y64 = real_sh_matrix(16,az64,el64);
assert(isequal(size(Y64),[64 289]),'SH direction grid mismatch.');

% Each row stores full subject-wise TEST values, not only fold averages.
rows = struct('ear',{},'fold',{},'M',{},'lambda',{},'val',{}, ...
    'test',{},'obs',{},'unobs',{},'oracle',{},'subjectIDs',{});
seen = zeros(96,2);

% Per-fold validation-only lambda selection, then frozen held-out TEST
for ear=cfg.ears
    for fold=cfg.folds
        fprintf('\n========== Ear %d | Fold %d ==========\n',ear,fold);
        P = load(pcaPath(cfg,fold,ear),'basis','meanVec','meta');
        pm = P.meta;
        tr = double(pm.trainIdx(:));
        va = double(pm.valIdx(:));
        te = double(pm.testIdx(:));
        B = double(P.basis);
        mu = double(P.meanVec(:));
        assert(strcmp(char(pm.targetMode),'magnitude_linear_nmse') && ...
            pm.fold==fold && pm.ear==ear && pm.latentDim==64 && ...
            isequal(double(pm.subjectIDs(:)),subjectIDs) && ...
            numel(tr)==70 && numel(va)==10 && numel(te)==16 && ...
            isempty(intersect(tr,va)) && isempty(intersect(tr,te)) && ...
            isempty(intersect(va,te)) && ...
            isequal(size(B),[64*2049 64]) && numel(mu)==64*2049 && ...
            max(abs(double(pm.dirs64(:))-double(dirs64(:))))<1e-10 && ...
            norm(B'*B-eye(64),'fro')<1e-3, ...
            'R64 PCA basis or subject split is incompatible at fold%d ear%d.',fold,ear);
        seen(te,ear)=seen(te,ear)+1;

        selections = loadOrBuildSelections(cfg,D,pm,fold,ear,tr,subjectIDs,dirs64);
        for a=2:numel(selections)
            assert(all(ismember(selections{a-1}.vmfIdx(:), ...
                selections{a}.vmfIdx(:))), ...
                'Frequency nesting broken between M%d and M%d.', ...
                cfg.Mlist(a-1),cfg.Mlist(a));
        end

        % VAL is loaded/evaluated BEFORE TEST. No TEST tuning.
        gtVal = double(loadTargets(cfg.dataDir,subjectIDs,va,ear,Y64, ...
            pm.dbFloor,pm.fs));
        EVal = sum(gtVal.^2,1);
        zVal = B'*(gtVal-mu);
        oracleSSEVal = max(0,sum((gtVal-mu).^2,1)-sum(zVal.^2,1));
        reg = diag([ones(32,1);cfg.r64ExtraPenalty*ones(32,1)]);
        chosen = zeros(numel(cfg.Mlist),1);
        valScores = zeros(numel(cfg.Mlist),1);
        gram = cell(numel(cfg.Mlist),1);
        gramScale = zeros(numel(cfg.Mlist),1);
        obsIndices = cell(numel(cfg.Mlist),1);
        for a=1:numel(cfg.Mlist)
            sel = selections{a};
            obsIdx = observedRows(sel.fftBins);
            BS = B(obsIdx,:);
            G = BS'*BS;
            s = trace(G)/64;
            assert(isfinite(s) && s>0,'Invalid Gram scaling at M%d.',sel.M);
            v = buildObserved(D,va,ear,sel.vmfIdx,fitDirs,double(dirs64));
            Q = BS'*(v-mu(obsIdx));
            curve = zeros(numel(cfg.lambdas),1);
            for j=1:numel(cfg.lambdas)
                alpha = cfg.lambdas(j)/s;
                z = (reg+alpha*G)\(alpha*Q);
                curve(j) = mean(100*(oracleSSEVal+sum((z-zVal).^2,1))./EVal);
            end
            [valScores(a),j] = min(curve);
            chosen(a) = cfg.lambdas(j);
            gram{a} = G;
            gramScale(a) = s;
            obsIndices{a} = obsIdx;
            fprintf('  M%-3d | VAL %.3f%% | lambda %g\n', ...
                sel.M,valScores(a),chosen(a));
            if j==numel(cfg.lambdas)
                fprintf('    Note: best lambda is at the maximum grid boundary.\n');
            end
        end
        clear gtVal EVal zVal oracleSSEVal

        % Hyperparameters are now frozen for this fold. Open held-out TEST.
        gtTest = double(loadTargets(cfg.dataDir,subjectIDs,te,ear,Y64, ...
            pm.dbFloor,pm.fs));
        E = sum(gtTest.^2,1);
        zGT = B'*(gtTest-mu);
        oracleSSE = max(0,sum((gtTest-mu).^2,1)-sum(zGT.^2,1));
        oracleTest = 100*oracleSSE./E;
        fprintf('  R64 PCA oracle TEST: %.3f%%\n',mean(oracleTest));
        fprintf('  HELD-OUT TEST (%d subjects):\n',numel(te));
        for a=1:numel(cfg.Mlist)
            sel = selections{a};
            obsIdx = obsIndices{a};
            BS = B(obsIdx,:);
            v = buildObserved(D,te,ear,sel.vmfIdx,fitDirs,double(dirs64));
            Q = BS'*(v-mu(obsIdx));
            alpha = chosen(a)/gramScale(a);
            z = (reg+alpha*gram{a})\(alpha*Q);
            fullSSE = max(0,oracleSSE+sum((z-zGT).^2,1));
            obsGT = gtTest(obsIdx,:);
            obsSSE = sum((mu(obsIdx)+BS*z-obsGT).^2,1);
            otherSSE = max(0,fullSSE-obsSSE);
            Eobs = sum(obsGT.^2,1);
            Eother = E-Eobs;
            assert(all(E>0) && all(Eobs>0) && all(Eother>0));
            fullNmse = 100*fullSSE./E;
            obsNmse = 100*obsSSE./Eobs;
            unobsNmse = 100*otherSSE./Eother;
            rows(end+1) = struct('ear',ear,'fold',fold, ...
                'M',sel.M,'lambda',chosen(a),'val',valScores(a), ...
                'test',fullNmse,'obs',obsNmse,'unobs',unobsNmse, ...
                'oracle',oracleTest,'subjectIDs',subjectIDs(te).'); %#ok<SAGROW>
            fprintf('    M%-3d | TEST %6.3f%% +/- %.3f%% | OBS %.3f%% | UNOBS %.3f%%\n', ...
                sel.M,mean(fullNmse),std(fullNmse),mean(obsNmse),mean(unobsNmse));
        end
        clear gtTest P B mu
    end
end

% Summary: exactly one held-out prediction per subject/ear/M
for ear=cfg.ears
    if isequal(sort(cfg.folds(:)),(1:6).')
        assert(all(seen(:,ear)==1), ...
            'TEST split must cover each of 96 subjects exactly once (ear%d).',ear);
    else
        assert(all(seen(:,ear)<=1), ...
            'TEST subject is duplicated among selected folds (ear%d).',ear);
    end
end
fprintf('\n================ HELD-OUT TEST SUMMARY | vMF-ONLY R64 ================\n');
for ear=cfg.ears
    fprintf('\nEar %d | %d held-out subjects\n',ear,16*numel(cfg.folds));
    fprintf('%-5s %10s %10s %10s %10s %10s\n', ...
        'M','TEST NMSE','SD','OBS','UNOBS','ORACLE');
    for M=cfg.Mlist
        selected = rows([rows.ear]==ear & [rows.M]==M);
        assert(numel(selected)==numel(cfg.folds),'Missing fold results.');
        score = [selected.test]; obs=[selected.obs]; other=[selected.unobs];
        oracle=[selected.oracle];
        assert(numel(score)==16*numel(cfg.folds),'Missing TEST subjects.');
        fprintf('%-5d %9.3f%% %9.3f%% %9.3f%% %9.3f%% %9.3f%%\n', ...
            M,mean(score),std(score),mean(obs),mean(other),mean(oracle));
    end
end
fprintf('\nBOTH EARS: %d ear-observations, %d distinct subjects.\n', ...
    16*numel(cfg.folds)*numel(cfg.ears),16*numel(cfg.folds));
allMeans = zeros(numel(cfg.Mlist),1);
allSD = zeros(numel(cfg.Mlist),1);
for a=1:numel(cfg.Mlist)
    M = cfg.Mlist(a);
    selected = rows([rows.M]==M);
    score = [selected.test];
    allMeans(a) = mean(score); allSD(a) = std(score);
    fprintf('  M%-3d R64 | TEST %.3f%% +/- %.3f%% | N=%d\n', ...
        M,allMeans(a),allSD(a),numel(score));
end
fprintf('\nLambda chosen on validation within each fold; TEST not used to tune lambda.\n');
fprintf('R64 and penalty ratio 20 held fixed. No encoder or PCA training.\n');
fprintf('All five frequency sets are nested; saved selections are loaded when available.\n');
fprintf('This comparison of M values is exploratory after examining prior TEST results.\n');

%% Visualization (optional, just one figure)
if cfg.makePlot
    figure('Color','w','Name','vMF-only R64 | M ablation');
    errorbar(cfg.Mlist,allMeans,allSD,'-o','LineWidth',1.3,'MarkerSize',6);
    grid on; xlabel('Observed frequency count M');
    ylabel('Held-out full-band NMSE (%)');
    title('Both ears, six folds (error bars = subject/ear SD)');
    xticks(cfg.Mlist);
end

%% Functions
function f=pcaPath(c,fold,ear)
    f=fullfile(c.rootDir,'results','magnitude_linear_nmse_pca_basis_R64', ...
        sprintf('fold_%d_ear_%d.mat',fold,ear));
end

function obsRows=observedRows(fftBins)
    fftBins=double(fftBins(:));
    obsRows=reshape(bsxfun(@plus,(fftBins.'-1)*64,(1:64).'),[],1);
end

function choices=loadOrBuildSelections(cfg,D,meta,fold,ear,tr,subjectIDs,dirs64)
    % Fast path: reuse all five saved selections from the standalone selector.
    mList=[8 16 32 64 128];
    paths=cell(1,numel(mList));
    for k=1:numel(mList)
        paths{k}=fullfile(cfg.selectionDir, ...
            sprintf('frequency_%g_%g_M%d_fold%d_ear%d.mat', ...
            cfg.rangeHz(1),cfg.rangeHz(2),mList(k),fold,ear));
    end
    if all(cellfun(@isfile,paths))
        choices=cell(1,numel(mList));
        for k=1:numel(mList)
            T=load(paths{k},'selection');
            assert(isfield(T,'selection'),'Missing selection in: %s',paths{k});
            choices{k}=T.selection;
            verifySelection(choices{k},cfg,D,meta,fold,ear,tr,subjectIDs);
            assert(choices{k}.M==mList(k),'Unexpected M in: %s',paths{k});
            if k>1
                assert(all(ismember(double(choices{k-1}.vmfIdx(:)), ...
                    double(choices{k}.vmfIdx(:)))), ...
                    'Saved selections are not nested at fold%d ear%d.',fold,ear);
            end
        end
        fprintf('  Reusing all five saved nested frequency selections.\n');
        return;
    end
    anchors = [32 64 128];
    nAnchor = numel(anchors);
    files = cell(nAnchor,1);
    have = false(nAnchor,1);
    anchorSel = cell(nAnchor,1);
    for a=1:nAnchor
        M=anchors(a);
        files{a}=fullfile(cfg.selectionDir, ...
            sprintf('frequency_%g_%g_M%d_fold%d_ear%d.mat', ...
            cfg.rangeHz(1),cfg.rangeHz(2),M,fold,ear));
        have(a)=isfile(files{a});
        if have(a)
            T=load(files{a},'selection');
            assert(isfield(T,'selection'),'Invalid selection MAT: %s',files{a});
            anchorSel{a}=T.selection;
            verifySelection(anchorSel{a},cfg,D,meta,fold,ear,tr,subjectIDs);
        end
    end

    % Compute PC1 ranking using ONLY training vMF maps. This also supplies
    % the ranking needed to choose M8/M16 from the M32 anchor.
    candidates = find(double(D.frequencies(:))>=cfg.rangeHz(1) & ...
        double(D.frequencies(:))<=cfg.rangeHz(2));
    freq = double(D.frequencies(candidates));
    nF=numel(candidates);
    assert(nF>=128,'Not enough candidate frequencies.');
    X=zeros(numel(tr),64,nF,'single');
    for f=1:nF
        for i=1:numel(tr)
            y=selectorMap(D.allModels{tr(i),candidates(f),ear},dirs64);
            X(i,:,f)=single(y(:).');
        end
        if mod(f,500)==0 || f==nF
            fprintf('  PC1 train-only maps: %d/%d frequencies\n',f,nF);
        end
    end
    X=double(X);
    centered=X-mean(X,1);
    Z=reshape(permute(centered,[1 3 2]),[],64);
    C=Z'*Z;
    C=(C+C')/2;
    [V,L]=eig(C,'vector');
    [~,iPC]=max(real(L));
    pc=reshape(Z*V(:,iPC),numel(tr),nF);
    priority=var(pc,0,1).';
    assert(all(isfinite(priority(:))) && any(priority>0),'Invalid PC1 ranking.');
    [~,order]=sort(priority,'descend');
    fftStep=median(diff(double(meta.freqHz(:))));
    preferredGap=max(1,ceil(cfg.preferredSpacingHz/fftStep-1e-10));

    % Preserve existing anchor selections. Missing anchors use precisely
    % the original M32 -> M64 -> M128 train-only PC1 selection procedure.
    previousIdx=[];
    for a=1:nAnchor
        M=anchors(a);
        if have(a)
            assert(all(ismember(previousIdx,anchorSel{a}.vmfIdx(:))), ...
                'Saved selections are not nested at M%d.',M);
            previousIdx=double(anchorSel{a}.vmfIdx(:));
            fprintf('  Reusing saved M%d frequency selection.\n',M);
            continue;
        end
        [found,seeds]=ismember(previousIdx,candidates);
        assert(all(found),'Invalid nesting seed indices.');
        maxGap=min(preferredGap,max(1,floor(0.82*(nF-1)/(M-1))));
        [chosen,gap]=coverageChoice(freq,priority,order,cfg.rangeHz,M,maxGap,seeds);
        vIdx=candidates(sort(chosen));
        anchorSel{a}=makeSelection(M,vIdx,cfg,D,meta,fold,ear,tr,subjectIDs,gap, ...
            'train-only PC1 in memory');
        verifySelection(anchorSel{a},cfg,D,meta,fold,ear,tr,subjectIDs);
        previousIdx=vIdx(:);
        fprintf('  Generated M%d train-only selection in memory.\n',M);
        if cfg.saveGeneratedSelections
            if ~isfolder(cfg.selectionDir),mkdir(cfg.selectionDir);end
            selection=anchorSel{a}; %#ok<NASGU>
            save(files{a},'selection');
        end
    end
    for a=2:nAnchor
        assert(all(ismember(anchorSel{a-1}.vmfIdx(:),anchorSel{a}.vmfIdx(:))), ...
            'M32/M64/M128 anchor nesting failed.');
    end

    % Pick M8 first, then extend to M16, both subsets of the ORIGINAL M32.
    % 50% uniform-band coverage and PC1 ranking are retained. Working only
    % with the M32 anchor preserves historical M32/M64/M128 TEST numbers.
    anchor32=double(anchorSel{1}.vmfIdx(:));
    [found,loc]=ismember(anchor32,candidates);
    assert(all(found) && numel(unique(loc))==32,'M32 anchor not on FFT grid.');
    scores32=priority(loc);
    freq32=double(D.frequencies(anchor32));
    [~,order32]=sort(scores32,'descend');
    [sel8,~]=coverageChoice(freq32,scores32,order32,cfg.rangeHz,8,1,[]);
    [sel16,~]=coverageChoice(freq32,scores32,order32,cfg.rangeHz,16,1,sel8);
    idx8=anchor32(sort(sel8)); idx16=anchor32(sort(sel16));
    s8=makeSelection(8,idx8,cfg,D,meta,fold,ear,tr,subjectIDs,1, ...
        'train-only PC1 subset of M32');
    s16=makeSelection(16,idx16,cfg,D,meta,fold,ear,tr,subjectIDs,1, ...
        'train-only PC1 subset of M32');
    verifySelection(s8,cfg,D,meta,fold,ear,tr,subjectIDs);
    verifySelection(s16,cfg,D,meta,fold,ear,tr,subjectIDs);

    choices={s8,s16,anchorSel{1},anchorSel{2},anchorSel{3}};
    if cfg.saveGeneratedSelections
        if ~isfolder(cfg.selectionDir),mkdir(cfg.selectionDir);end
        for a=1:2
            selection=choices{a}; %#ok<NASGU>
            out=fullfile(cfg.selectionDir, ...
                sprintf('frequency_%g_%g_M%d_fold%d_ear%d.mat', ...
                cfg.rangeHz(1),cfg.rangeHz(2),selection.M,fold,ear));
            if ~isfile(out),save(out,'selection');end
        end
    end
    fprintf('  Nested selections: %s\n',mat2str(cellfun(@(s)s.M,choices)));
end

function s=makeSelection(M,vIdx,cfg,D,meta,fold,ear,tr,subjectIDs,gap,source)
    vIdx=double(vIdx(:));
    hz=double(D.frequencies(vIdx));
    outHz=double(meta.freqHz(:));
    [freqErr,fb]=min(abs(outHz-hz.'),[],1);
    fb=fb(:);
    assert(max(freqErr(:))<0.05 && numel(unique(fb))==M, ...
        'Selected frequency and PCA FFT grids do not align.');
    s=struct('fold',fold,'ear',ear,'M',M,'rangeHz',cfg.rangeHz, ...
        'vmfIdx',vIdx,'fftBins',fb,'freqHz',hz(:), ...
        'trainIdx',tr(:),'trainSubjectIDs',subjectIDs(tr), ...
        'spacingBins',gap,'source',source,'coverageCells',M/2);
end

function verifySelection(s,cfg,D,meta,fold,ear,tr,subjectIDs)
    idx=double(s.vmfIdx(:)); bins=double(s.fftBins(:));
    hz=double(s.freqHz(:)); src=double(D.frequencies(:));
    out=double(meta.freqHz(:)); M=s.M;
    cells=min(M/2,max(1,floor((hz-cfg.rangeHz(1))/ ...
        (diff(cfg.rangeHz)/(M/2)))+1));
    assert(s.fold==fold && s.ear==ear && ...
        isequal(double(s.rangeHz(:)),double(cfg.rangeHz(:))) && ...
        isequal(double(s.trainIdx(:)),double(tr(:))) && ...
        isequal(double(s.trainSubjectIDs(:)),double(subjectIDs(tr))) && ...
        numel(idx)==M && numel(bins)==M && numel(hz)==M && ...
        numel(unique(idx))==M && all(idx>=1 & idx<=numel(src)) && ...
        all(idx==round(idx)) && all(diff(idx)>0) && ...
        all(bins>=2 & bins<=numel(out)) && all(bins==round(bins)) && ...
        numel(unique(bins))==M && isequal(bins,idx+1) && ...
        all(hz>=cfg.rangeHz(1) & hz<=cfg.rangeHz(2)) && ...
        max(abs(src(idx)-hz))<0.05 && max(abs(out(bins)-hz))<0.05 && ...
        all(accumarray(cells(:),1,[M/2 1])>=1), ...
        'Invalid frequency selection: ear%d fold%d M%d.',ear,fold,M);
end

function [chosen,gapUsed]=coverageChoice(freq,priority,order,rangeHz,M,maxGap,seeds)
    nF=numel(freq);
    nCells=M/2;
    edges=linspace(rangeHz(1),rangeHz(2),nCells+1);
    cellID=min(nCells,max(1,floor((freq-rangeHz(1))/ ...
        ((rangeHz(2)-rangeHz(1))/nCells))+1));
    assert(all(accumarray(cellID(:),1,[nCells 1])>0),'Empty frequency coverage cells.');
    score=(double(priority(:))-min(priority))/max(max(priority)-min(priority),eps);
    chosen=[]; gapUsed=0;
    for gap=maxGap:-1:1
        [test,ok]=chooseAtGap(freq,score,order,cellID,edges,M,gap,seeds);
        if ok,chosen=test;gapUsed=gap;return;end
    end
    error('Unable to build %d frequency selection.',M);
end

function [chosen,ok]=chooseAtGap(freq,score,order,cellID,edges,M,gap,seeds)
    nF=numel(freq);
    nCells=numel(edges)-1;
    chosen=seeds(:);
    ok=false;
    if numel(unique(seeds))~=numel(seeds) || any(diff(sort(seeds))<gap)
        return;
    end
    available=true(nF,1);
    for j=1:numel(seeds)
        k=seeds(j);
        available(max(1,k-gap+1):min(nF,k+gap-1))=false;
    end
    covered=false(nCells,1);
    if ~isempty(seeds),covered(unique(cellID(seeds)))=true;end
    while any(~covered)
        missing=find(~covered);
        counts=zeros(numel(missing),1);
        for a=1:numel(missing)
            counts(a)=sum(available & cellID==missing(a));
        end
        if any(counts==0),return;end
        [~,a]=min(counts);
        c=missing(a);
        candidates=find(available & cellID==c);
        mid=(edges(c)+edges(c+1))/2;
        halfWidth=(edges(c+1)-edges(c))/2;
        merits=score(candidates)-0.07*abs(freq(candidates)-mid)/halfWidth;
        [~,ix]=max(merits);
        k=candidates(ix);
        chosen(end+1,1)=k; %#ok<AGROW>
        covered(c)=true;
        available(max(1,k-gap+1):min(nF,k+gap-1))=false;
    end
    for j=1:numel(order)
        if numel(chosen)==M,break;end
        k=order(j);
        if available(k)
            chosen(end+1,1)=k; %#ok<AGROW>
            available(max(1,k-gap+1):min(nF,k+gap-1))=false;
        end
    end
    ok=numel(chosen)==M && all(accumarray(cellID(chosen),1,[nCells 1])>=1);
end

function y=selectorMap(vm,dirs)
    % EXACT original selector convention; see hrtf_select_frequencies.m.
    assert(~isempty(vm),'Missing K10 vMF mixture.');
    p=double(vm.pi(:)); k=double(vm.kappa(:));
    centers=double(vm.mu); amp=double(vm.scale);
    assert(numel(p)==10 && isequal(size(centers),[10 3]) && ...
        all(p>=0) && all(k>=0) && isfinite(amp));
    logits=(dirs*centers').*k.'-logSphereZ(k).';
    y=amp*(exp(logits)*p);
    assert(isequal(size(y),[64 1]) && all(isfinite(y(:))));
end

function z=logSphereZ(k)
    k=double(k(:));z=zeros(size(k));
    a=k<1e-3; b=k>=1e-3 & k<20; c=k>=20;
    t=k(a);z(a)=log(4*pi)+log1p(t.^2/6+t.^4/120);
    t=k(b);z(b)=log(4*pi)+log(sinh(t)./t);
    t=k(c);z(c)=log(2*pi)+t-log(t)+log1p(-exp(-2*t));
end

function A=loadTargets(dataDir,subjectIDs,ids,ear,Y64,floorMag,fs)
    A=zeros(64*2049,numel(ids),'single');
    lastPos=[]; Ym=[];
    for i=1:numel(ids)
        sid=subjectIDs(ids(i));
        f=fullfile(dataDir,sprintf('pp%d_HRIRs_measured.sofa',sid));
        if ~isfile(f),f=fullfile(dataDir,sprintf('pp%03d_HRIRs_measured.sofa',sid));end
        assert(isfile(f),'Missing SOFA pp%d.',sid);
        sofa=SOFAload(f);
        assert(abs(double(sofa.Data.SamplingRate)-double(fs))<1e-3, ...
            'Sample rate mismatch at pp%d.',sid);
        pos=double(sofa.SourcePosition(:,1:2));
        if ~isequal(pos,lastPos)
            Ym=real_sh_matrix(16,deg2rad(pos(:,1)),deg2rad(pos(:,2)));
            lastPos=pos;
        end
        h=squeeze(sofa.Data.IR(:,ear,:));
        H=fft(double(h),4096,2);
        sh=Ym\H(:,1:2049);
        mag=max(abs(Y64*sh),floorMag);
        assert(isequal(size(mag),[64 2049]) && all(isfinite(mag(:))));
        A(:,i)=single(mag(:));
    end
end

function y=buildObserved(D,ids,ear,vmfIdx,fitDirs,dirs64)
    M=numel(vmfIdx);N=numel(ids);
    y=zeros(64*M,N);
    for i=1:N
        for m=1:M
            vm=D.allModels{ids(i),vmfIdx(m),ear};
            block=(m-1)*64+(1:64);
            y(block,i)=vmfMagnitude64(vm,fitDirs,dirs64);
        end
    end
end

function y=vmfMagnitude64(vm,fitDirs,dirs64)
    % ORIGINAL normalization: model.scale / sum on FITTING directions.
    assert(~isempty(vm),'Missing fitted vMF model.');
    p=double(vm.pi(:).'); k=double(vm.kappa(:).');
    centers=double(vm.mu); scale=double(vm.scale);
    K=numel(k);
    assert(K==10 && isequal(size(centers),[K 3]) && ...
        all(p>=0) && all(k>=0) && isfinite(scale));
    logC=-log(4*pi)*ones(1,K);
    ok=k>=1e-8;
    logSinh=k(ok)-log(2)+log1p(-exp(-2*k(ok)));
    logC(ok)=log(k(ok))-log(4*pi)-logSinh;
    w=log(max(p,realmin))+logC;
    Vfit=exp(bsxfun(@plus,(fitDirs*centers.').*k,w));
    V64=exp(bsxfun(@plus,(dirs64*centers.').*k,w));
    normFit=sum(Vfit(:));
    assert(isfinite(normFit) && normFit>0,'Invalid vMF fitting normalizer.');
    y=scale*sum(V64,2)/normFit;
    assert(isequal(size(y),[64 1]) && all(isfinite(y(:))));
end
