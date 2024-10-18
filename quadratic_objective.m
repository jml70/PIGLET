function [f, grad, hess] = quadratic_objective(x, CtC, CtY)
    arguments
        x         (:,1)             % optimisation variable
        CtC       (:,:)   double    % normal matrix for each timestep
        CtY       (:,1)   double    % observation vector for each timestep
    end

    %% evaluate residual
    Sx          = 1/2*(CtC + CtC')*x;
    f           = dot(x, Sx - 2*CtY, 1);
    grad        = 2*Sx - 2*CtY;
    if nargout > 2
        hess    = CtC + CtC'; % optional Hessian output for trust-region algorithm
    end
end