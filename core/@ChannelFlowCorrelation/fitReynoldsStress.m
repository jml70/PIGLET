function uiuj_mean = fitReynoldsStress(obj, lambdaU, applyBC)
    % fitMeanFlow(lambda)
    %
    % fit correlation function to training data for mean flow
    %
    % Input:
    %   lambda      (1,1)   smoothness penalty, >=0
    arguments
        obj         (1,1)   ChannelFlowCorrelation
        lambdaU     (1,1)   double {mustBeNonnegative} = 0
        applyBC     (1,1)   logical = true
    end

    %% construct derivative penalty on knots
    % note: this weights all knots equally, so curvature penalty is strongest
    % near wall
    fprintf('fitting reynolds stress:\n');
    % define second order gradient penalty
    D2_x1           = obj.splinebasis(unique(obj.knots{1}), 2);
    DtD             = D2_x1.' * D2_x1;
    % evaluate spline fit
    Sigma           = obj.CtC_UU + lambdaU * DtD;
    fprintf('    rcond(Sigma) = %g\n', rcond(full(Sigma)));
    fprintf('    rcond(C''C) = %g\n', rcond(full(obj.CtC_UU)));
    
    %% define wall boundary condition
    % add symmetry condition for wall
    % B(x)*alpha = 0 at x=x_wall
    B0_wall         = obj.splinebasis(obj.xwall, 0); % basis function
    B1_wall         = obj.splinebasis(obj.xwall, 1); % first derivative
    uu_wall         = zeros(length(obj.xwall), 1);

    %% solve regularised system with linear equality constraints
    if applyBC
        % constrained solution using lsqlineq
        obj.alphaUU = lsqlineq(Sigma, obj.CtY_UU, [B0_wall; B1_wall], [uu_wall; uu_wall]);
    else
        obj.alphaUU = pagemldivide(Sigma, obj.CtY_UU);
    end
    
    %% evaluate on x1 grid
    B0_x1           = full(obj.splinebasis(obj.x1vec, 0));
    uiuj_mean       = pagemtimes(full(B0_x1), obj.alphaUU);
end
