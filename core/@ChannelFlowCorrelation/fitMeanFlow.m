function [U_mean] = fitMeanFlow(obj, lambdaU)
    % fitMeanFlow(lambda)
    %
    % fit correlation function to training data for mean flow
    %
    % Input:
    %   lambda      (1,1)   smoothness penalty, >=0
    arguments
        obj         (1,1)   ChannelFlowCorrelation
        lambdaU     (1,1)   double {mustBeNonnegative} = 0
    end

    %% construct derivative penalty on knots
    % note: this weights all knots equally, so curvature penalty is strongest
    % near wall
    fprintf('fitting mean flow:\n');
    % define second order gradient penalty
    D2_x1           = obj.splinebasis(unique(obj.knots{1}), 2);
    DtD             = D2_x1.' * D2_x1;
    % evaluate spline fit
    Sigma           = obj.CtC_U + lambdaU * DtD;
    fprintf('    rcond(Sigma) = %g\n', rcond(full(Sigma)));
    fprintf('    rcond(C''C) = %g\n', rcond(full(obj.CtC_U)));
    
    %% define wall boundary condition
    % add symmetry condition for wall
    % B(x)*alpha = 0 at x=x_wall
    B0_wall         = obj.splinebasis(obj.xwall, 0); % basis function
    U_wall          = zeros(length(obj.xwall), 1);

    %% solve regularised system with linear equality constraints
    % constrained solution using lsqlineq
    obj.alphaU      = zeros(obj.n_basis(1), 3);
    obj.alphaU(:,2) = lsqlineq(Sigma, obj.CtY_U(:,2), B0_wall, U_wall);
    
    %% evaluate on x1 grid
    B0_x1           = obj.splinebasis(obj.x1vec, 0);
    U_mean          = B0_x1 * obj.alphaU;
end
