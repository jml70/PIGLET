function [f, gradf] = isotropic_objective(x, CtC, CtY)
    arguments
        x                           % optimisation variable
        CtC       (1,:)   cell      % normal matrix for each timestep
        CtY       (1,:)   cell      % observation vector for each timestep
    end
    n_t = length(CtC);
    assert(length(CtY) == n_t, 'expected length(d) to match length(C)');

    %% reshape
    x   = reshape(x, [], n_t);

    %% evaluate residual
    f           = 0;
    gradf       = cell(n_t,1);
    for it = 1 : n_t
        % evaluate residual
        S           = 1/2*(CtC{it} + CtC{it}');
        Sx          = S*x(:,it);
        res         = dot(x(:,it), Sx - 2*CtY{it}, 1);
        grad        = 2*Sx - 2*CtY{it};
        % add to sum
        f           = f + res;
        gradf{it}   = grad;
    end
    gradf=cell2mat(gradf);
end